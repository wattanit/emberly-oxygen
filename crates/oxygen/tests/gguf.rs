//! The GGUF reader (FR-11, FR-12, Spec §3.1): header, every metadata value type, the tensor directory, the
//! alignment and the data offset, and a typed error for each way a file can be wrong. The last tests read the
//! pinned official file's directory (plan task 2.3).

use emberly_oxygen::gguf::{Gguf, GgufError, GgmlType, Value};

// ---- a builder for GGUF bytes, in the test (HC-3: the reader is judged against bytes written independently)
#[derive(Default)]
struct B {
    kv: Vec<u8>,
    nkv: u64,
    ti: Vec<u8>,
    nt: u64,
    data: Vec<u8>,
    version: u32,
}

fn s(out: &mut Vec<u8>, t: &str) {
    out.extend((t.len() as u64).to_le_bytes());
    out.extend(t.as_bytes());
}

impl B {
    fn new() -> Self {
        Self { version: 3, ..Default::default() }
    }
    fn kv(&mut self, key: &str, ty: u32, value: &[u8]) -> &mut Self {
        s(&mut self.kv, key);
        self.kv.extend(ty.to_le_bytes());
        self.kv.extend(value);
        self.nkv += 1;
        self
    }
    fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, bytes: usize, align: usize) -> &mut Self {
        while self.data.len() % align != 0 {
            self.data.push(0);
        }
        s(&mut self.ti, name);
        self.ti.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            self.ti.extend(d.to_le_bytes());
        }
        self.ti.extend(ty.to_le_bytes());
        self.ti.extend((self.data.len() as u64).to_le_bytes());
        self.data.extend(std::iter::repeat_n(0xAB, bytes));
        self.nt += 1;
        self
    }
    fn build(&self, align: usize) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend(self.nt.to_le_bytes());
        out.extend(self.nkv.to_le_bytes());
        out.extend(&self.kv);
        out.extend(&self.ti);
        while out.len() % align != 0 {
            out.push(0);
        }
        out.extend(&self.data);
        out
    }
}

fn str_value(t: &str) -> Vec<u8> {
    let mut v = vec![];
    s(&mut v, t);
    v
}

#[test]
fn fr11_every_metadata_value_type_is_read() {
    let mut b = B::new();
    b.kv("t.u8", 0, &[200]).kv("t.i8", 1, &[(-5i8) as u8]).kv("t.u16", 2, &60000u16.to_le_bytes());
    b.kv("t.i16", 3, &(-30000i16).to_le_bytes()).kv("t.u32", 4, &4_000_000_000u32.to_le_bytes());
    b.kv("t.i32", 5, &(-2_000_000_000i32).to_le_bytes()).kv("t.f32", 6, &1.5f32.to_le_bytes());
    b.kv("t.bool", 7, &[1]).kv("t.str", 8, &str_value("héllo"));
    b.kv("t.u64", 10, &u64::MAX.to_le_bytes()).kv("t.i64", 11, &i64::MIN.to_le_bytes());
    b.kv("t.f64", 12, &2.25f64.to_le_bytes());
    let mut arr = 8u32.to_le_bytes().to_vec(); // array of strings
    arr.extend(2u64.to_le_bytes());
    arr.extend(str_value("a"));
    arr.extend(str_value("bc"));
    b.kv("t.arr_str", 9, &arr);
    let mut arr = 5u32.to_le_bytes().to_vec(); // array of i32
    arr.extend(3u64.to_le_bytes());
    for x in [1i32, -2, 3] {
        arr.extend(x.to_le_bytes());
    }
    b.kv("t.arr_i32", 9, &arr);
    let g = Gguf::parse(&b.build(32)).unwrap();
    assert_eq!(g.version(), 3);
    assert_eq!(g.get("t.u8"), Some(&Value::U8(200)));
    assert_eq!(g.get("t.i8"), Some(&Value::I8(-5)));
    assert_eq!(g.get("t.u16"), Some(&Value::U16(60000)));
    assert_eq!(g.get("t.i16"), Some(&Value::I16(-30000)));
    assert_eq!(g.get("t.u32"), Some(&Value::U32(4_000_000_000)));
    assert_eq!(g.get("t.i32"), Some(&Value::I32(-2_000_000_000)));
    assert_eq!(g.get("t.f32"), Some(&Value::F32(1.5)));
    assert_eq!(g.get("t.bool"), Some(&Value::Bool(true)));
    assert_eq!(g.get("t.str"), Some(&Value::String("héllo".into())));
    assert_eq!(g.get("t.u64"), Some(&Value::U64(u64::MAX)));
    assert_eq!(g.get("t.i64"), Some(&Value::I64(i64::MIN)));
    assert_eq!(g.get("t.f64"), Some(&Value::F64(2.25)));
    assert_eq!(g.get_strings("t.arr_str").unwrap(), ["a", "bc"]);
    assert_eq!(g.get("t.arr_i32").unwrap().as_i64_vec().unwrap(), [1, -2, 3]);
    assert_eq!(g.get("missing"), None);
}

#[test]
fn spec3_1_the_tensor_directory_gives_names_dimensions_types_sizes_and_offsets() {
    let mut b = B::new();
    b.tensor("a.f32", &[4, 3], 0, 48, 32);
    b.tensor("b.f16", &[8], 1, 16, 32);
    b.tensor("c.q4_0", &[64, 2, 3], 2, 18 * 2 * 2 * 3, 32); // 64 per row = 2 blocks of 32
    b.tensor("d.q6_k", &[512, 2], 14, 210 * 4, 32); // 512 per row = 2 superblocks
    let bytes = b.build(32);
    let g = Gguf::parse(&bytes).unwrap();
    let names: Vec<_> = g.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a.f32", "b.f16", "c.q4_0", "d.q6_k"]);
    let c = g.tensor("c.q4_0").unwrap();
    assert_eq!((c.dims.as_slice(), c.kind, c.elements(), c.byte_size()), (&[64u64, 2, 3][..], GgmlType::Q4_0, 384, 216));
    assert_eq!(g.tensor("d.q6_k").unwrap().kind, GgmlType::Q6K);
    assert_eq!(g.tensor("d.q6_k").unwrap().byte_size(), 840);
    for t in g.tensors() {
        let data = g.tensor_bytes(&bytes, t);
        assert_eq!(data.len() as u64, t.byte_size(), "{}", t.name);
        assert!(data.iter().all(|&x| x == 0xAB), "{} starts at the data section, aligned", t.name);
        assert_eq!(t.offset % 32, 0);
    }
}

#[test]
fn spec3_1_alignment_comes_from_the_file_and_defaults_to_32() {
    let mut b = B::new();
    b.kv("general.alignment", 4, &64u32.to_le_bytes());
    b.tensor("x", &[4], 0, 16, 64).tensor("y", &[4], 0, 16, 64);
    let bytes = b.build(64);
    let g = Gguf::parse(&bytes).unwrap();
    assert_eq!(g.alignment(), 64);
    assert_eq!(g.tensor("y").unwrap().offset, 64);
    assert_eq!(g.tensor_bytes(&bytes, g.tensor("y").unwrap()).len(), 16);
    let mut b = B::new();
    b.tensor("x", &[4], 0, 16, 32);
    assert_eq!(Gguf::parse(&b.build(32)).unwrap().alignment(), 32);
}

#[test]
fn fr12_each_way_a_file_can_be_wrong_is_a_typed_error_that_names_it() {
    let mut good = B::new();
    good.kv("k", 4, &1u32.to_le_bytes()).tensor("w", &[32], 2, 18, 32);
    let bytes = good.build(32);
    assert!(Gguf::parse(&bytes).is_ok());

    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert!(matches!(Gguf::parse(&bad), Err(GgufError::BadMagic)), "magic");

    let mut b = good_with_version(2);
    assert!(matches!(Gguf::parse(&b.build(32)), Err(GgufError::UnsupportedVersion(2))), "version");
    b.version = 3;

    // truncated at every length: never a panic, always an error
    for n in 0..bytes.len() - 1 {
        assert!(Gguf::parse(&bytes[..n]).is_err(), "truncated at {n}");
    }

    let mut b = B::new();
    b.kv("k", 99, &[0]);
    let e = Gguf::parse(&b.build(32)).unwrap_err();
    assert!(matches!(e, GgufError::UnknownValueType { code: 99, .. }) && e.to_string().contains('k'), "{e}");

    let mut b = B::new();
    b.tensor("weird", &[32], 4242, 18, 32);
    let e = Gguf::parse(&b.build(32)).unwrap_err();
    assert!(matches!(e, GgufError::UnknownTensorType { code: 4242, .. }) && e.to_string().contains("weird"), "{e}");

    let mut b = B::new();
    b.tensor("big", &[1 << 40], 0, 4, 32);
    let e = Gguf::parse(&b.build(32)).unwrap_err();
    assert!(matches!(e, GgufError::TensorOutOfRange { .. }) && e.to_string().contains("big"), "{e}");

    let mut b = B::new();
    b.tensor("ragged", &[33], 2, 18, 32); // 33 is not a whole number of 32-weight blocks
    let e = Gguf::parse(&b.build(32)).unwrap_err();
    assert!(matches!(e, GgufError::RaggedRow { .. }) && e.to_string().contains("ragged"), "{e}");

    // an absurd count is refused before anything is allocated for it
    let mut huge = bytes.clone();
    huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Gguf::parse(&huge).is_err());

    // a string longer than the file
    let mut b = B::new();
    b.kv("k", 8, &u64::MAX.to_le_bytes());
    assert!(Gguf::parse(&b.build(32)).is_err());
}

fn good_with_version(v: u32) -> B {
    let mut b = B::new();
    b.version = v;
    b.tensor("w", &[32], 2, 18, 32);
    b
}

// ---- the pinned official file (plan task 2.3)
const PINNED: &str = "../../models/gemma-4-26b-a4b-it/gemma-4-26B_q4_0-it.gguf";

#[test]
fn fr89_the_pinned_files_directory_matches_what_the_plan_recorded() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(PINNED);
    let file = emberly_oxygen::gguf::MappedFile::open(&path).expect("the pinned GGUF (plan task 2.1)");
    let g = Gguf::parse(file.bytes()).unwrap();
    assert_eq!(g.get_str("general.architecture"), Some("gemma4"));
    assert_eq!(g.tensors().len(), 658);
    let mut counts = std::collections::BTreeMap::new();
    let mut bytes = std::collections::BTreeMap::new();
    for t in g.tensors() {
        *counts.entry(t.kind.name()).or_insert(0usize) += 1;
        *bytes.entry(t.kind.name()).or_insert(0u64) += t.byte_size();
    }
    println!("TYPES {counts:?}\nBYTES {bytes:?}");
    assert_eq!(counts.get("F32"), Some(&392));
    assert_eq!(counts.get("Q4_0"), Some(&265));
    assert_eq!(counts.get("Q6_K"), Some(&1), "the one tensor that is neither Q4_0 nor F32");
    assert_eq!(counts.len(), 3, "no other type, F16 included: {counts:?}");
    assert_eq!(g.tensor("token_embd.weight").unwrap().kind, GgmlType::Q6K);
    assert_eq!(g.tensor("token_embd.weight").unwrap().dims, [2816, 262144]);
    assert_eq!(bytes["Q4_0"], 13_771_929_600);
    assert_eq!(bytes["Q6_K"], 605_552_640);
    // every tensor lies inside the file
    for t in g.tensors() {
        assert_eq!(g.tensor_bytes(file.bytes(), t).len() as u64, t.byte_size());
    }
}
