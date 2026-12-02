//! Resume equivalence: halting at decode-step boundaries
//! and at the end of the prompt, checkpointing, restoring and continuing
//! gives the uninterrupted stream, byte for byte.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

mod common;

use common::*;
use proptest::prelude::*;
use selvedge_watch::{
    verify_text, Digest, Effect, Event, NotificationPolicy, SimSequence, State, TokenKind,
    TriggerPolicy,
};

/// A small deterministic generator, so a failure names its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn prompt(rng: &mut Rng, len: u64) -> Vec<u8> {
    (0..len)
        .map(|_| u8::try_from(rng.below(256)).unwrap())
        .collect()
}

/// The uninterrupted stream and its final state bytes.
fn straight(seed: u64, prompt: &[u8], steps: u64) -> (Vec<u8>, Vec<u8>) {
    let mut seq = SimSequence::new(seed);
    seq.feed_prompt(prompt);
    for _ in 0..steps {
        seq.step();
    }
    (seq.generated().to_vec(), seq.save())
}

/// Halts at the end of the prompt (when `halt_prompt`) and at each decode
/// step listed in `halts`: serialise, drop, check the digest, restore from
/// the bytes alone, continue.
fn interrupted(
    seed: u64,
    prompt: &[u8],
    steps: u64,
    halt_prompt: bool,
    halts: &[u64],
) -> (Vec<u8>, Vec<u8>) {
    let mut seq = SimSequence::new(seed);
    seq.feed_prompt(prompt);
    let halt = |seq: SimSequence| {
        let bytes = seq.save();
        let digest = Digest::of(&bytes);
        drop(seq);
        let restored = SimSequence::restore(&bytes).unwrap();
        assert_eq!(restored.checkpoint_digest(), digest);
        restored
    };
    if halt_prompt {
        seq = halt(seq);
    }
    for step in 0..steps {
        seq.step();
        if halts.contains(&step) {
            seq = halt(seq);
        }
    }
    (seq.generated().to_vec(), seq.save())
}

#[test]
fn thousands_of_sequences_resume_byte_identically() {
    let mut rng = Rng(0x5eed);
    let (mut at_prompt_end, mut at_decode_step) = (0u32, 0u32);
    for seed in 0..2_000u64 {
        let prompt_len = rng.below(48);
        let steps = 1 + rng.below(96);
        let prompt = prompt(&mut rng, prompt_len);
        let halt_prompt = seed % 3 != 1;
        let halts: Vec<u64> = (0..steps).filter(|_| rng.below(5) == 0).collect();
        at_prompt_end += u32::from(halt_prompt);
        at_decode_step += u32::try_from(halts.len()).unwrap();
        let expected = straight(seed, &prompt, steps);
        let got = interrupted(seed, &prompt, steps, halt_prompt, &halts);
        assert_eq!(got, expected, "seed {seed}");
    }
    assert!(at_prompt_end > 1_000 && at_decode_step > 5_000);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1_200, ..ProptestConfig::default() })]

    #[test]
    fn a_halt_anywhere_leaves_the_stream_unchanged(
        seed in any::<u64>(),
        prompt in proptest::collection::vec(any::<u8>(), 0..48),
        steps in 1u64..80,
        halt_prompt in any::<bool>(),
        mask in any::<u128>(),
    ) {
        let halts: Vec<u64> = (0..steps).filter(|s| mask >> (s % 128) & 1 == 1).collect();
        prop_assert_eq!(
            interrupted(seed, &prompt, steps, halt_prompt, &halts),
            straight(seed, &prompt, steps)
        );
    }
}

#[test]
fn a_tampered_checkpoint_changes_the_stream() {
    // The test would pass vacuously if restore ignored its bytes.
    let mut seq = SimSequence::new(1);
    seq.feed_prompt(b"abc");
    seq.step();
    let mut bytes = seq.save();
    let i = 12;
    bytes[i] ^= 1;
    let restored = SimSequence::restore(&bytes).unwrap();
    assert_ne!(restored.checkpoint_digest(), seq.checkpoint_digest());
    assert!(SimSequence::restore(&bytes[..bytes.len() - 1]).is_err());
}

/// The same property through the controller: it halts on the toy's alarm
/// flags, the world writes the checkpoint bytes, and the engine restores
/// from the checkpoint the `ResumeEngine` effect names.
#[test]
fn the_controller_resumes_a_thousand_sequences_byte_identically() {
    let mut rng = Rng(77);
    let mut world = World::running(policy(
        TriggerPolicy::FirstAlarm,
        NotificationPolicy::RetriedAndRecorded { max_attempts: 2 },
    ));
    let (mut prompt_halts, mut decode_halts) = (0u32, 0u32);
    for seed in 0..1_000u64 {
        let prompt_len = 1 + rng.below(40);
        let steps = 1 + rng.below(80);
        let prompt = prompt(&mut rng, prompt_len);
        let expected = straight(seed, &prompt, steps);

        let mut seq = SimSequence::new(seed);
        world.send(Event::SequenceStart).unwrap();
        // The engine evaluates the prompt as one micro-batch; flags are
        // reported afterwards, and a halt takes effect before the first
        // sampled token.
        let mut flags = Vec::new();
        for token in &prompt {
            seq.feed_prompt(&[*token]);
            flags.push(seq.alarm(6));
        }
        let mut position = 0u64;
        for flag in flags {
            world
                .send(Event::Token {
                    position,
                    token: TokenKind::Prompt,
                    alarm: flag,
                })
                .unwrap();
            position += 1;
        }
        for step in 0..steps {
            if world.c.state() == State::Stopped {
                if step == 0 {
                    prompt_halts += 1;
                } else {
                    decode_halts += 1;
                }
                seq = checkpoint_and_restore(&mut world, seq);
            }
            seq.step();
            assert_eq!(
                world.c.state(),
                State::Run,
                "the engine decoded while halted"
            );
            world
                .send(Event::Token {
                    position,
                    token: TokenKind::Sampled,
                    alarm: seq.alarm(6),
                })
                .unwrap();
            position += 1;
        }
        if world.c.state() == State::Stopped {
            decode_halts += 1;
            seq = checkpoint_and_restore(&mut world, seq);
        }
        world.send(Event::SequenceEnd).unwrap();
        assert_eq!(
            (seq.generated().to_vec(), seq.save()),
            expected,
            "seed {seed}"
        );
    }
    assert!(
        prompt_halts > 20 && decode_halts > 100,
        "{prompt_halts} {decode_halts}"
    );
    // Every halt settled, and the whole record verifies.
    world.settle_ok();
    let summary = verify_text(&world.record_text()).unwrap();
    assert!(summary.resume_permitted);
    assert_eq!(summary.incidents, summary.resumes);
    assert_eq!(world.c.counters().sequences, 1_000);
    assert!(world.c.counters().halted_per_1000_sequences().unwrap() > 0.0);
}

/// Carries out the halt: saves the sequence to bytes, answers every effect,
/// and restores from the bytes named by the resume effect.
fn checkpoint_and_restore(world: &mut World, seq: SimSequence) -> SimSequence {
    let bytes = seq.save();
    drop(seq);
    world.checkpoint = Some(Digest::of(&bytes));
    let before = world.log.len();
    world.settle_ok();
    let resumed = world.log[before..]
        .iter()
        .find_map(|e| match e {
            Effect::ResumeEngine { checkpoint_sha256 } => Some(checkpoint_sha256.clone()),
            _ => None,
        })
        .expect("the controller resumed");
    assert_eq!(resumed, Digest::of(&bytes));
    SimSequence::restore(&bytes).unwrap()
}
