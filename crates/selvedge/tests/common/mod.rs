//! A small GGUF writer for the command-line tests.
#![allow(
    dead_code,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

pub const T_U8: u32 = 0;
pub const T_U32: u32 = 4;
pub const T_I32: u32 = 5;
pub const T_F32: u32 = 6;
pub const T_BOOL: u32 = 7;
pub const T_STRING: u32 = 8;
pub const T_ARRAY: u32 = 9;
pub const T_U64: u32 = 10;

pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_BF16: u32 = 30;

pub fn string(bytes: &[u8]) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

/// One tensor to write.
#[derive(Clone)]
pub struct Spec {
    pub name: Vec<u8>,
    pub dims: Vec<u64>,
    /// Overrides the written dimension count (to lie about it).
    pub n_dims: Option<u32>,
    pub ty: u32,
    pub data: Vec<u8>,
    /// Explicit relative offset; otherwise placed automatically.
    pub offset: Option<u64>,
}

/// A GGUF file under construction.
#[derive(Clone)]
pub struct Gguf {
    pub version: u32,
    pub alignment: u64,
    pub kvs: Vec<(Vec<u8>, u32, Vec<u8>)>,
    pub tensors: Vec<Spec>,
    /// Order in which auto-placed tensor data is laid out (indices into `tensors`).
    pub data_order: Option<Vec<usize>>,
    /// Pad the data after the last tensor to the alignment, as gguf-py does.
    pub pad_end: bool,
    pub trailing: Vec<u8>,
    pub tensor_count: Option<u64>,
    pub kv_count: Option<u64>,
}

/// A written file and where things landed.
pub struct Built {
    pub bytes: Vec<u8>,
    pub header_len: usize,
    pub data_offset: usize,
    /// Absolute data offset of each tensor, in directory order.
    pub offsets: Vec<usize>,
}

fn align(n: u64, a: u64) -> u64 {
    n.div_ceil(a) * a
}

impl Gguf {
    pub fn new(version: u32) -> Self {
        Self {
            version,
            alignment: 32,
            kvs: Vec::new(),
            tensors: Vec::new(),
            data_order: None,
            pad_end: true,
            trailing: Vec::new(),
            tensor_count: None,
            kv_count: None,
        }
    }

    pub fn kv(mut self, key: &str, ty: u32, value: Vec<u8>) -> Self {
        self.kvs.push((key.as_bytes().to_vec(), ty, value));
        self
    }

    pub fn kv_u32(self, key: &str, v: u32) -> Self {
        self.kv(key, T_U32, v.to_le_bytes().to_vec())
    }

    pub fn kv_str(self, key: &str, v: &[u8]) -> Self {
        self.kv(key, T_STRING, string(v))
    }

    pub fn kv_str_array(self, key: &str, items: &[&[u8]]) -> Self {
        let mut value = T_STRING.to_le_bytes().to_vec();
        value.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            value.extend_from_slice(&string(item));
        }
        self.kv(key, T_ARRAY, value)
    }

    /// Sets `general.alignment` (as a u32 metadata entry) and uses it.
    pub fn with_alignment(mut self, a: u32) -> Self {
        self.alignment = u64::from(a);
        self.kv_u32("general.alignment", a)
    }

    pub fn tensor(mut self, name: &str, dims: &[u64], ty: u32, data: Vec<u8>) -> Self {
        self.tensors.push(Spec {
            name: name.as_bytes().to_vec(),
            dims: dims.to_vec(),
            n_dims: None,
            ty,
            data,
            offset: None,
        });
        self
    }

    pub fn build(&self) -> Built {
        let a = self.alignment.max(1);
        // Place data.
        let order: Vec<usize> = self
            .data_order
            .clone()
            .unwrap_or_else(|| (0..self.tensors.len()).collect());
        let mut rel = vec![0u64; self.tensors.len()];
        let mut cursor = 0u64;
        for &i in &order {
            let t = &self.tensors[i];
            let off = t.offset.unwrap_or_else(|| align(cursor, a));
            rel[i] = off;
            cursor = cursor.max(off.saturating_add(t.data.len() as u64));
        }
        for (i, t) in self.tensors.iter().enumerate() {
            if let Some(off) = t.offset {
                rel[i] = off;
            }
        }

        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&self.version.to_le_bytes());
        let tc = self.tensor_count.unwrap_or(self.tensors.len() as u64);
        let kc = self.kv_count.unwrap_or(self.kvs.len() as u64);
        out.extend_from_slice(&tc.to_le_bytes());
        out.extend_from_slice(&kc.to_le_bytes());
        for (key, ty, value) in &self.kvs {
            out.extend_from_slice(&string(key));
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(value);
        }
        for (i, t) in self.tensors.iter().enumerate() {
            out.extend_from_slice(&string(&t.name));
            let n = t.n_dims.unwrap_or(t.dims.len() as u32);
            out.extend_from_slice(&n.to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.to_le_bytes());
            out.extend_from_slice(&rel[i].to_le_bytes());
        }
        let header_len = out.len();
        let data_offset = if self.tensors.is_empty() {
            header_len
        } else {
            align(header_len as u64, a) as usize
        };
        out.resize(data_offset, 0);
        let mut data_end = 0usize;
        for (i, t) in self.tensors.iter().enumerate() {
            if t.data.is_empty() {
                continue;
            }
            let start = data_offset + rel[i] as usize;
            let end = start + t.data.len();
            if out.len() < end {
                out.resize(end, 0);
            }
            out[start..end].copy_from_slice(&t.data);
            data_end = data_end.max(end);
        }
        if self.pad_end && !self.tensors.is_empty() {
            let data_end = data_end.max(data_offset);
            let padded = data_offset + align((data_end - data_offset) as u64, a) as usize;
            out.resize(padded.max(out.len()), 0);
        }
        out.extend_from_slice(&self.trailing);
        Built {
            bytes: out,
            header_len,
            data_offset,
            offsets: rel
                .iter()
                .map(|&r| data_offset.wrapping_add(r as usize))
                .collect(),
        }
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A typical small model: metadata, a vocabulary and four tensors of mixed dtypes.
pub fn sample(version: u32) -> Gguf {
    let mut q8 = vec![0x00, 0x38]; // d = 0.5
    q8.extend((0..32).map(|i| (i as i8 - 16) as u8));
    Gguf::new(version)
        .kv_str("general.architecture", b"llama")
        .kv_str("tokenizer.chat_template", b"{{ messages }}")
        .kv_str_array("tokenizer.ggml.tokens", &[b"<s>", b"hello", b"world"])
        .kv_u32("llama.block_count", 2)
        .tensor("a.weight", &[3], GGML_F32, f32_bytes(&[1.0, -2.0, 0.25]))
        .tensor(
            "b.weight",
            &[4],
            GGML_F16,
            vec![0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0xff, 0x7b],
        )
        .tensor("c.weight", &[32], GGML_Q8_0, q8)
        .tensor(
            "d.weight",
            &[2, 2],
            GGML_BF16,
            vec![0x80, 0x3f, 0x00, 0xc0, 0x49, 0x40, 0x00, 0x00],
        )
}

/// Runs the `selvedge` binary with `args`.
pub fn cli<I, S>(args: I) -> std::process::Output
where
    I: IntoIterator<Item = S>,
    S: AsRef<std::ffi::OsStr>,
{
    std::process::Command::new(env!("CARGO_BIN_EXE_selvedge"))
        .args(args)
        .output()
        .expect("binary runs")
}

/// Output bytes as text.
pub fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The exit status, with stdout and stderr shown on mismatch.
pub fn expect_status(out: &std::process::Output, status: i32, what: &str) {
    assert_eq!(
        out.status.code(),
        Some(status),
        "{what}\nstdout: {}\nstderr: {}",
        lossy(&out.stdout),
        lossy(&out.stderr)
    );
}

/// Fails if `text` holds any character `char::escape_debug` would escape,
/// other than newline and tab (and the printable `"`, `'` and `\`).
pub fn terminal_safe(text: &str, what: &str) {
    for c in text.chars() {
        let printable =
            matches!(c, '\n' | '\t' | '"' | '\'' | '\\') || c.escape_debug().eq(std::iter::once(c));
        assert!(
            printable,
            "{what}: raw U+{:04X} reached the terminal: {text:?}",
            u32::from(c)
        );
    }
}

/// Checks both streams of `out` with [`terminal_safe`] and that nothing
/// panicked.
pub fn output_safe(out: &std::process::Output, what: &str) {
    let stderr = lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "{what}: {stderr}");
    terminal_safe(&lossy(&out.stdout), &format!("{what} stdout"));
    terminal_safe(&stderr, &format!("{what} stderr"));
}

/// The repository's test vectors.
pub fn testdata() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
}

/// A safetensors file of F32 tensors, in the order given.
pub fn safetensors_f32(tensors: &[(&str, &[u64], &[f32])]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut data = Vec::new();
    for (i, (name, shape, values)) in tensors.iter().enumerate() {
        let start = data.len();
        data.extend(f32_bytes(values));
        if i > 0 {
            header.push(',');
        }
        let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
        header.push_str(&format!(
            "{}:{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
            serde_json::to_string(name).unwrap(),
            shape.join(","),
            data.len()
        ));
    }
    header.push('}');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend(data);
    out
}
