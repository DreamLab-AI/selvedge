//! The device record: where and with which numeric settings an envelope
//! was computed, and what that implies for recomputing it elsewhere.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::text::{check_extra_key, Label};
use crate::{Error, MAX_DEVICE_EXTRA_BYTES, MAX_DEVICE_EXTRA_DEPTH, MAX_EXTRA_KEYS};

/// The member names [`Device`] gives a type to. Every other member of a
/// device record is kept in [`Device::extra`].
pub const DEVICE_KEYS: [&str; 8] = [
    "compute_capability",
    "deterministic_algorithms",
    "device",
    "dtype",
    "float32_matmul_precision",
    "gpu",
    "tf32",
    "torch",
];

/// A CUDA compute capability written `major.minor`, such as `8.9`: one or
/// two decimal digits, a full stop, one or two decimal digits, no leading
/// zero on a two-digit part.
///
/// ```
/// use selvedge_envelope::ComputeCapability;
///
/// assert_eq!(ComputeCapability::new("8.9")?.as_str(), "8.9");
/// assert!(ComputeCapability::new("sm_89").is_err());
/// assert!(ComputeCapability::new("08.9").is_err());
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ComputeCapability(String);

impl ComputeCapability {
    /// Validates a compute capability.
    ///
    /// # Errors
    ///
    /// [`Error::Text`] unless the text is `major.minor` as described above.
    pub fn new(text: impl Into<String>) -> Result<Self, Error> {
        let text = text.into();
        let part = |p: &str| {
            matches!(p.len(), 1 | 2)
                && p.bytes().all(|b| b.is_ascii_digit())
                && !(p.len() == 2 && p.starts_with('0'))
        };
        match text.split_once('.') {
            Some((major, minor)) if part(major) && part(minor) => Ok(Self(text)),
            _ => Err(Error::Text {
                what: "compute capability",
                reason: "must be major.minor, such as 8.9",
            }),
        }
    }

    /// The text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for ComputeCapability {
    type Error = Error;
    fn try_from(text: String) -> Result<Self, Error> {
        Self::new(text)
    }
}

impl From<ComputeCapability> for String {
    fn from(value: ComputeCapability) -> Self {
        value.0
    }
}

/// One row of the closed GPU name table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuArchitecture {
    /// The device name exactly as `torch.cuda.get_device_name` reports it.
    pub gpu: &'static str,
    /// The architecture family, such as `Ada`.
    pub family: &'static str,
    /// The compute capability, `major.minor`.
    pub compute_capability: &'static str,
}

/// The closed table that maps a device name to its architecture when a
/// record carries no `compute_capability`. Names match byte for byte; no
/// substring, prefix or case-insensitive matching is done, and a name not
/// listed here has no known architecture. It holds exactly the two cards
/// measured on this estate; a further row needs a device-name string
/// observed from `torch.cuda.get_device_name` on real hardware, and a new
/// schema version.
pub const GPU_ARCHITECTURES: [GpuArchitecture; 2] = [
    GpuArchitecture {
        gpu: "NVIDIA RTX 6000 Ada Generation",
        family: "Ada",
        compute_capability: "8.9",
    },
    GpuArchitecture {
        gpu: "NVIDIA RTX A6000",
        family: "Ampere",
        compute_capability: "8.6",
    },
];

/// Looks a device name up in [`GPU_ARCHITECTURES`], byte for byte.
///
/// ```
/// use selvedge_envelope::gpu_architecture;
///
/// assert_eq!(gpu_architecture("NVIDIA RTX A6000").unwrap().compute_capability, "8.6");
/// assert!(gpu_architecture("NVIDIA RTX A6000 ").is_none());
/// assert!(gpu_architecture("RTX A6000").is_none());
/// ```
#[must_use]
pub fn gpu_architecture(gpu: &str) -> Option<&'static GpuArchitecture> {
    GPU_ARCHITECTURES.iter().find(|row| row.gpu == gpu)
}

/// A free-form JSON value in a device record: anything but a
/// non-integral number, whose text would not survive canonical
/// serialisation unchanged. Objects may not repeat a member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtraValue {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A non-negative integer.
    Unsigned(u64),
    /// A negative integer.
    Negative(i64),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<ExtraValue>),
    /// An object, members sorted by name.
    Object(BTreeMap<String, ExtraValue>),
}

impl ExtraValue {
    /// Nesting depth: 0 for a scalar, 1 for an array or object of
    /// scalars, and so on.
    #[must_use]
    pub fn depth(&self) -> usize {
        match self {
            Self::Array(items) => {
                1usize.saturating_add(items.iter().map(Self::depth).max().unwrap_or(0))
            }
            Self::Object(members) => {
                1usize.saturating_add(members.values().map(Self::depth).max().unwrap_or(0))
            }
            _ => 0,
        }
    }
}

impl Serialize for ExtraValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::Unsigned(n) => serializer.serialize_u64(*n),
            Self::Negative(n) => serializer.serialize_i64(*n),
            Self::String(s) => serializer.serialize_str(s),
            Self::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Object(members) => {
                let mut map = serializer.serialize_map(Some(members.len()))?;
                for (k, v) in members {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for ExtraValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ExtraValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON value without non-integral numbers")
            }
            fn visit_unit<E: de::Error>(self) -> Result<ExtraValue, E> {
                Ok(ExtraValue::Null)
            }
            fn visit_none<E: de::Error>(self) -> Result<ExtraValue, E> {
                Ok(ExtraValue::Null)
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> Result<ExtraValue, E> {
                Ok(ExtraValue::Bool(v))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<ExtraValue, E> {
                Ok(ExtraValue::Unsigned(v))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<ExtraValue, E> {
                Ok(u64::try_from(v).map_or(ExtraValue::Negative(v), ExtraValue::Unsigned))
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<ExtraValue, E> {
                Err(E::custom(
                    "a device extra value may not hold a non-integral number; write it as a string",
                ))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<ExtraValue, E> {
                Ok(ExtraValue::String(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<ExtraValue, E> {
                Ok(ExtraValue::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ExtraValue, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ExtraValue::Array(items))
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<ExtraValue, M::Error> {
                let mut members = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    if members.contains_key(&key) {
                        return Err(de::Error::custom(format!(
                            "member {} appears twice in a device extra value",
                            selvedge_tensor::escape_for_terminal(&key)
                        )));
                    }
                    let value = map.next_value()?;
                    members.insert(key, value);
                }
                Ok(ExtraValue::Object(members))
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// The hardware and numeric settings an envelope was computed with, as a
/// PyTorch producer records them.
///
/// The typed members are the keys such a producer writes, plus an optional
/// `compute_capability`. Each may be absent (`None`) when the producer did
/// not record it; [`comparability`] then reports what it cannot establish
/// rather than guessing. Every other member is kept in `extra` and written
/// back unchanged, so a producer's record survives a round trip with the same
/// canonical text.
///
/// ```
/// use selvedge_envelope::{comparability, Comparability, Device};
///
/// let ada: Device = serde_json::from_str(r#"{
///     "device": "cuda", "gpu": "NVIDIA RTX 6000 Ada Generation", "dtype": "float32",
///     "tf32": false, "float32_matmul_precision": "highest", "torch": "2.13.0",
///     "deterministic_algorithms": "True",
///     "torch_native_overrides_deregistered": ["aten::example"]
/// }"#)?;
/// assert_eq!(ada.extra.len(), 1);
/// assert_eq!(comparability(&ada, &ada), Comparability::SameArchitecture);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Device {
    /// Framework device type, such as `cuda`.
    pub device: Option<Label>,
    /// Device name as `torch.cuda.get_device_name` reports it.
    pub gpu: Option<Label>,
    /// Compute capability, if recorded. PyTorch producers often omit it.
    pub compute_capability: Option<ComputeCapability>,
    /// Element type the activations were computed in, such as `float32`.
    pub dtype: Option<Label>,
    /// Whether TF32 matmuls were allowed.
    pub tf32: Option<bool>,
    /// `torch.get_float32_matmul_precision()`, such as `highest`.
    pub float32_matmul_precision: Option<Label>,
    /// Framework version.
    pub torch: Option<Label>,
    /// The deterministic-algorithms setting, as text.
    pub deterministic_algorithms: Option<Label>,
    /// Every other member, by name (see [`crate::MAX_EXTRA_KEYS`]). A name
    /// may not be one of [`DEVICE_KEYS`].
    pub extra: BTreeMap<String, ExtraValue>,
}

impl Device {
    /// Checks `extra`: key form and count, that no key shadows a typed
    /// member, nesting depth and canonical size.
    ///
    /// # Errors
    ///
    /// [`Error::Text`] for a bad key or a key that is a typed member's
    /// name; [`Error::Limit`] above [`MAX_EXTRA_KEYS`],
    /// [`MAX_DEVICE_EXTRA_DEPTH`] or [`MAX_DEVICE_EXTRA_BYTES`].
    pub fn validate(&self) -> Result<(), Error> {
        if self.extra.len() > MAX_EXTRA_KEYS {
            return Err(Error::Limit {
                what: "device extra keys",
                value: crate::to_u64(self.extra.len()),
                max: crate::to_u64(MAX_EXTRA_KEYS),
            });
        }
        for (key, value) in &self.extra {
            check_extra_key(key)?;
            if DEVICE_KEYS.contains(&key.as_str()) {
                return Err(Error::Text {
                    what: "device extra key",
                    reason: "is the name of a typed device member",
                });
            }
            let depth = value.depth();
            if depth > MAX_DEVICE_EXTRA_DEPTH {
                return Err(Error::Limit {
                    what: "device extra nesting depth",
                    value: crate::to_u64(depth),
                    max: crate::to_u64(MAX_DEVICE_EXTRA_DEPTH),
                });
            }
        }
        let value = serde_json::to_value(&self.extra)
            .map_err(|_| Error::Internal("device extra failed to serialise"))?;
        let size = crate::to_u64(selvedge_tensor::canonical_json(&value).len());
        if size > MAX_DEVICE_EXTRA_BYTES {
            return Err(Error::Limit {
                what: "device extra canonical size",
                value: size,
                max: MAX_DEVICE_EXTRA_BYTES,
            });
        }
        Ok(())
    }
}

impl Serialize for Device {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        let labels = [
            ("device", &self.device),
            ("gpu", &self.gpu),
            ("dtype", &self.dtype),
            ("float32_matmul_precision", &self.float32_matmul_precision),
            ("torch", &self.torch),
            ("deterministic_algorithms", &self.deterministic_algorithms),
        ];
        for (name, value) in labels {
            if let Some(value) = value {
                map.serialize_entry(name, value)?;
            }
        }
        if let Some(value) = &self.compute_capability {
            map.serialize_entry("compute_capability", value)?;
        }
        if let Some(value) = self.tf32 {
            map.serialize_entry("tf32", &value)?;
        }
        for (key, value) in &self.extra {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for Device {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Device;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a device record object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Device, M::Error> {
                let mut device = Device::default();
                let mut seen = BTreeSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "device member {} appears twice",
                            selvedge_tensor::escape_for_terminal(&key)
                        )));
                    }
                    // A typed member is a value, never null: omit it instead,
                    // so the canonical text does not gain or lose members.
                    match key.as_str() {
                        "device" => device.device = Some(map.next_value()?),
                        "gpu" => device.gpu = Some(map.next_value()?),
                        "compute_capability" => {
                            device.compute_capability = Some(map.next_value()?);
                        }
                        "dtype" => device.dtype = Some(map.next_value()?),
                        "tf32" => device.tf32 = Some(map.next_value()?),
                        "float32_matmul_precision" => {
                            device.float32_matmul_precision = Some(map.next_value()?);
                        }
                        "torch" => device.torch = Some(map.next_value()?),
                        "deterministic_algorithms" => {
                            device.deterministic_algorithms = Some(map.next_value()?);
                        }
                        _ => {
                            let value: ExtraValue = map.next_value()?;
                            device.extra.insert(key, value);
                        }
                    }
                }
                device
                    .validate()
                    .map_err(|e| de::Error::custom(e.to_string()))?;
                Ok(device)
            }
        }
        deserializer.deserialize_map(V)
    }
}

/// Deserialises an optional value whose member must be present, as `null`
/// or a value.
pub(crate) fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// What the device records imply for recomputing an envelope on the
/// scoring hardware. A statement of fact about the two records, not an
/// assessment of either envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Comparability {
    /// Same architecture and numeric settings. With TF32 off and matmul
    /// precision `highest`, a recomputation on the card that computed the
    /// envelope was measured to agree to about [`crate::MEASURED_SAME_CARD_REL`]
    /// relative, and on another card of the same architecture to differ by up
    /// to about [`crate::MEASURED_SAME_ARCHITECTURE_REL`], above
    /// [`crate::RECON_TOL`]. A device record does not identify the card, so
    /// recomputing the envelope directly on the scoring hardware is advised.
    /// Other settings were not measured.
    SameArchitecture,
    /// Same numeric settings on a different architecture. With TF32 off
    /// and matmul precision `highest`, differences up to about
    /// [`crate::MEASURED_CROSS_ARCHITECTURE_REL`] relative were measured,
    /// above [`crate::RECON_TOL`]; recomputing the envelope directly on the
    /// scoring hardware is advised.
    CrossArchitecture,
    /// A numeric setting (`dtype`, `tf32`, `float32_matmul_precision`)
    /// differs. The measured magnitudes above do not apply.
    IncompatibleSettings {
        /// The differing members.
        fields: Vec<&'static str>,
    },
    /// Something needed to decide could not be established for both
    /// devices: a numeric setting that is absent, or `architecture` when
    /// neither a shared `compute_capability`, an identical `gpu` nor a
    /// listed `gpu` settles it.
    Unknown {
        /// What could not be established.
        missing: Vec<&'static str>,
    },
}

impl fmt::Display for Comparability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SameArchitecture => f.write_str(
                "same architecture and numeric settings: recomputation measured to agree to about 2e-16 relative on the computing card and to differ by up to about 3e-3 on another card of that architecture (measured with TF32 off, matmul precision highest); direct recomputation on the scoring hardware advised",
            ),
            Self::CrossArchitecture => f.write_str(
                "different architecture, same numeric settings: differences up to about 1e-2 relative measured (with TF32 off, matmul precision highest); direct recomputation on the scoring hardware advised",
            ),
            Self::IncompatibleSettings { fields } => {
                write!(f, "numeric settings differ: {}", fields.join(", "))
            }
            Self::Unknown { missing } => {
                write!(f, "not established for both devices: {}", missing.join(", "))
            }
        }
    }
}

/// The architecture of one record when it has no `compute_capability` to
/// share: its own capability if recorded, else the table entry for its
/// `gpu`.
fn resolved(device: &Device) -> Option<&str> {
    device
        .compute_capability
        .as_ref()
        .map(ComputeCapability::as_str)
        .or_else(|| {
            device
                .gpu
                .as_ref()
                .and_then(|g| gpu_architecture(g.as_str()))
                .map(|row| row.compute_capability)
        })
}

/// Whether the two records are on the same architecture, or `None` if
/// that cannot be established.
fn same_architecture(a: &Device, b: &Device) -> Option<bool> {
    if let (Some(x), Some(y)) = (&a.compute_capability, &b.compute_capability) {
        return Some(x == y);
    }
    if let (Some(x), Some(y)) = (&a.gpu, &b.gpu) {
        if x == y {
            return Some(true);
        }
    }
    Some(resolved(a)? == resolved(b)?)
}

/// Compares the device an envelope was computed on with the device that
/// will score against it.
///
/// The rules, in order:
///
/// 1. A numeric setting (`dtype`, `tf32`, `float32_matmul_precision`)
///    present on both sides with different values gives
///    [`Comparability::IncompatibleSettings`], even if other members are
///    absent: a known difference is reported first.
/// 2. The architecture is established, if it can be:
///    - if both records carry `compute_capability`, they are compared;
///    - otherwise two identical `gpu` strings are the same architecture,
///      whether or not the name is in [`GPU_ARCHITECTURES`];
///    - otherwise each side's architecture is its `compute_capability`, or
///      the table entry for its `gpu`. An unlisted name has none; names
///      are never matched by substring.
/// 3. If the architecture or a numeric setting is not established for
///    both sides, [`Comparability::Unknown`] names what is missing
///    (`architecture` first, then the settings).
/// 4. Otherwise [`Comparability::SameArchitecture`] or
///    [`Comparability::CrossArchitecture`].
///
/// `device`, `torch`, `deterministic_algorithms` and `extra` do not take
/// part; [`descriptive_differences`] lists them.
///
/// ```
/// use selvedge_envelope::{comparability, Comparability, Device, Label};
///
/// let ada = Device {
///     gpu: Some(Label::new("NVIDIA RTX 6000 Ada Generation")?),
///     dtype: Some(Label::new("float32")?),
///     tf32: Some(false),
///     float32_matmul_precision: Some(Label::new("highest")?),
///     ..Device::default()
/// };
/// let ampere = Device { gpu: Some(Label::new("NVIDIA RTX A6000")?), ..ada.clone() };
/// assert_eq!(comparability(&ada, &ada), Comparability::SameArchitecture);
/// assert_eq!(comparability(&ada, &ampere), Comparability::CrossArchitecture);
/// let tf32 = Device { tf32: Some(true), ..ada.clone() };
/// assert_eq!(
///     comparability(&ada, &tf32),
///     Comparability::IncompatibleSettings { fields: vec!["tf32"] }
/// );
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[must_use]
pub fn comparability(envelope_device: &Device, scoring_device: &Device) -> Comparability {
    let (a, b) = (envelope_device, scoring_device);
    let settings: [(&'static str, Option<Cell<'_>>, Option<Cell<'_>>); 3] = [
        ("dtype", label(&a.dtype), label(&b.dtype)),
        ("tf32", a.tf32.map(Cell::Flag), b.tf32.map(Cell::Flag)),
        (
            "float32_matmul_precision",
            label(&a.float32_matmul_precision),
            label(&b.float32_matmul_precision),
        ),
    ];
    let differing: Vec<&'static str> = settings
        .iter()
        .filter(|(_, x, y)| matches!((x, y), (Some(x), Some(y)) if x != y))
        .map(|(name, _, _)| *name)
        .collect();
    if !differing.is_empty() {
        return Comparability::IncompatibleSettings { fields: differing };
    }
    let architecture = same_architecture(a, b);
    let mut missing = Vec::new();
    if architecture.is_none() {
        missing.push("architecture");
    }
    missing.extend(
        settings
            .iter()
            .filter(|(_, x, y)| x.is_none() || y.is_none())
            .map(|(name, _, _)| *name),
    );
    match architecture {
        Some(_) if !missing.is_empty() => Comparability::Unknown { missing },
        None => Comparability::Unknown { missing },
        Some(true) => Comparability::SameArchitecture,
        Some(false) => Comparability::CrossArchitecture,
    }
}

/// Members that do not affect [`comparability`] but differ between the two
/// records, or are present on only one side: `device`, `gpu`,
/// `compute_capability`, `torch`, `deterministic_algorithms`, and each
/// `extra` key by name.
///
/// ```
/// use selvedge_envelope::{descriptive_differences, Device, Label};
///
/// let a = Device { torch: Some(Label::new("2.13.0")?), ..Device::default() };
/// let b = Device { torch: Some(Label::new("2.12.1")?), ..Device::default() };
/// assert_eq!(descriptive_differences(&a, &b), vec!["torch".to_owned()]);
/// # Ok::<(), selvedge_envelope::Error>(())
/// ```
#[must_use]
pub fn descriptive_differences(a: &Device, b: &Device) -> Vec<String> {
    let named = [
        ("device", a.device != b.device),
        ("gpu", a.gpu != b.gpu),
        (
            "compute_capability",
            a.compute_capability != b.compute_capability,
        ),
        ("torch", a.torch != b.torch),
        (
            "deterministic_algorithms",
            a.deterministic_algorithms != b.deterministic_algorithms,
        ),
    ];
    let mut out: Vec<String> = named
        .iter()
        .filter(|(_, differs)| *differs)
        .map(|(name, _)| (*name).to_owned())
        .collect();
    let keys: BTreeSet<&String> = a.extra.keys().chain(b.extra.keys()).collect();
    out.extend(
        keys.into_iter()
            .filter(|k| a.extra.get(*k) != b.extra.get(*k))
            .cloned(),
    );
    out
}

/// One compared member's value.
#[derive(Debug, PartialEq, Eq)]
enum Cell<'a> {
    Text(&'a str),
    Flag(bool),
}

fn label(value: &Option<Label>) -> Option<Cell<'_>> {
    value.as_ref().map(|l| Cell::Text(l.as_str()))
}
