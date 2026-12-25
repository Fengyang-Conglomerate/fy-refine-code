//! Optional `serde` transparent serialization and checked deserialization support (applied only to domain carriers [`Subset<P, T>`], zero `unsafe`).
//!
//! - [`Serialize`]: transparently forwards to [`Subset::as_inner`], preserving the exact wire format of `T` (supports `T: ?Sized`);
//! - [`Deserialize`] (by-value `Subset<P, T>`, zero-copy borrowed `&'de Subset<P, T>`, and under `alloc`, heap-allocated DST `Box<Subset<..., str>>` / `Box<Subset<..., [T]>>` up to 1..=4 nesting layers): deserializes the underlying carrier first, then validates via
//!   [`Subset::try_from_val`] / [`Subset::try_from_ref`] / `try_from_box`, reporting failures through [`CheckErr`](super::exact::CheckErr)'s
//!   [`core::fmt::Display`] implementation (without requiring `T: Debug`).
//!   Note: due to upstream `serde`'s coherence constraint on `impl<T: Sized + Deserialize> Deserialize for Box<T>`, unbounded generic `T: ?Sized` nesting cannot be written; combine deeper constraints using `AndFork`/`AndThen`.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::pure::pred::PredOnView;
use crate::pure::view::HasView;

use super::Subset;
use super::exact::CheckPredOnView;

impl<P: PredOnView<T>, T: ?Sized + HasView + Serialize> Serialize for Subset<P, T> {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_inner().serialize(serializer)
    }
}

impl<'de, P: CheckPredOnView<T>, T: HasView + Deserialize<'de>> Deserialize<'de> for Subset<P, T> {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = T::deserialize(deserializer)?;
        Self::try_from_val(raw).map_err(serde::de::Error::custom)
    }
}

impl<'de, P: CheckPredOnView<T>, T: ?Sized + HasView + 'de> Deserialize<'de> for &'de Subset<P, T>
where
    &'de T: Deserialize<'de>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = <&'de T>::deserialize(deserializer)?;
        Subset::try_from_ref(raw).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P: CheckPredOnView<str>> Deserialize<'de> for alloc::boxed::Box<Subset<P, str>> {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = alloc::boxed::Box::<str>::deserialize(deserializer)?;
        Subset::try_from_box(raw).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P: CheckPredOnView<[T]>, T: Deserialize<'de>> Deserialize<'de>
    for alloc::boxed::Box<Subset<P, [T]>>
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = alloc::boxed::Box::<[T]>::deserialize(deserializer)?;
        Subset::try_from_box(raw).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P2, P1> Deserialize<'de> for alloc::boxed::Box<Subset<P2, Subset<P1, str>>>
where
    P1: CheckPredOnView<str>,
    P2: CheckPredOnView<Subset<P1, str>>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let inner = alloc::boxed::Box::<Subset<P1, str>>::deserialize(deserializer)?;
        Subset::try_from_box(inner).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P2, P1, T: Deserialize<'de>> Deserialize<'de>
    for alloc::boxed::Box<Subset<P2, Subset<P1, [T]>>>
where
    P1: CheckPredOnView<[T]>,
    P2: CheckPredOnView<Subset<P1, [T]>>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let inner = alloc::boxed::Box::<Subset<P1, [T]>>::deserialize(deserializer)?;
        Subset::try_from_box(inner).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P3, P2, P1> Deserialize<'de>
    for alloc::boxed::Box<Subset<P3, Subset<P2, Subset<P1, str>>>>
where
    P1: CheckPredOnView<str>,
    P2: CheckPredOnView<Subset<P1, str>>,
    P3: CheckPredOnView<Subset<P2, Subset<P1, str>>>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let inner = alloc::boxed::Box::<Subset<P2, Subset<P1, str>>>::deserialize(deserializer)?;
        Subset::try_from_box(inner).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P3, P2, P1, T: Deserialize<'de>> Deserialize<'de>
    for alloc::boxed::Box<Subset<P3, Subset<P2, Subset<P1, [T]>>>>
where
    P1: CheckPredOnView<[T]>,
    P2: CheckPredOnView<Subset<P1, [T]>>,
    P3: CheckPredOnView<Subset<P2, Subset<P1, [T]>>>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let inner = alloc::boxed::Box::<Subset<P2, Subset<P1, [T]>>>::deserialize(deserializer)?;
        Subset::try_from_box(inner).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P4, P3, P2, P1> Deserialize<'de>
    for alloc::boxed::Box<Subset<P4, Subset<P3, Subset<P2, Subset<P1, str>>>>>
where
    P1: CheckPredOnView<str>,
    P2: CheckPredOnView<Subset<P1, str>>,
    P3: CheckPredOnView<Subset<P2, Subset<P1, str>>>,
    P4: CheckPredOnView<Subset<P3, Subset<P2, Subset<P1, str>>>>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let inner = alloc::boxed::Box::<Subset<P3, Subset<P2, Subset<P1, str>>>>::deserialize(
            deserializer,
        )?;
        Subset::try_from_box(inner).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P4, P3, P2, P1, T: Deserialize<'de>> Deserialize<'de>
    for alloc::boxed::Box<Subset<P4, Subset<P3, Subset<P2, Subset<P1, [T]>>>>>
where
    P1: CheckPredOnView<[T]>,
    P2: CheckPredOnView<Subset<P1, [T]>>,
    P3: CheckPredOnView<Subset<P2, Subset<P1, [T]>>>,
    P4: CheckPredOnView<Subset<P3, Subset<P2, Subset<P1, [T]>>>>,
{
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let inner = alloc::boxed::Box::<Subset<P3, Subset<P2, Subset<P1, [T]>>>>::deserialize(
            deserializer,
        )?;
        Subset::try_from_box(inner).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::string::{String, ToString};
    use alloc::vec::Vec;
    use core::fmt;

    use serde::de::{self, Deserialize, Deserializer, Visitor};
    use serde::ser::{self, Impossible, Serialize, Serializer};

    use crate::func::cmp::{Gt0, GtConst};
    use crate::func::constant::{Const, Usize};
    use crate::func::int::IsEven;
    use crate::func::len::{IsNonEmpty, Len};
    use crate::func::wire::single::{ByRef, Then};
    use crate::pure::ty::IsBase;
    use crate::pure::view::HasView;
    use crate::subset::Subset;
    use crate::subset::float::{CanonicalF32, IntegerF32, RationalF32};

    #[derive(Debug, PartialEq)]
    enum MockVal<'a> {
        I32(i32),
        F32(f32),
        Str(&'a str),
        Bytes(&'a [u8]),
        #[cfg(feature = "alloc")]
        StrSeq(&'a [&'a str]),
    }

    #[derive(Debug, PartialEq)]
    enum OwnedMock {
        I32(i32),
        F32(u32),
        Str(String),
        Bytes(Vec<u8>),
    }

    #[derive(Debug, PartialEq, Eq)]
    struct MockErr(String);

    impl fmt::Display for MockErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl core::error::Error for MockErr {}

    impl ser::Error for MockErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    impl de::Error for MockErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct MockSerializer;

    impl Serializer for MockSerializer {
        type Ok = OwnedMock;
        type Error = MockErr;
        type SerializeSeq = Impossible<OwnedMock, MockErr>;
        type SerializeTuple = Impossible<OwnedMock, MockErr>;
        type SerializeTupleStruct = Impossible<OwnedMock, MockErr>;
        type SerializeTupleVariant = Impossible<OwnedMock, MockErr>;
        type SerializeMap = Impossible<OwnedMock, MockErr>;
        type SerializeStruct = Impossible<OwnedMock, MockErr>;
        type SerializeStructVariant = Impossible<OwnedMock, MockErr>;

        fn serialize_bool(self, _v: bool) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_i8(self, _v: i8) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_i16(self, _v: i16) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
            Ok(OwnedMock::I32(v))
        }
        fn serialize_i64(self, _v: i64) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_u8(self, _v: u8) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_u16(self, _v: u16) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_u32(self, _v: u32) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_u64(self, _v: u64) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
            Ok(OwnedMock::F32(v.to_bits()))
        }
        fn serialize_f64(self, _v: f64) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_char(self, _v: char) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
            Ok(OwnedMock::Str(String::from(v)))
        }
        fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
            Ok(OwnedMock::Bytes(v.to_vec()))
        }
        fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _value: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _value: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            Err(MockErr(String::from("unsupported")))
        }
    }

    #[cfg(feature = "alloc")]
    struct StrSliceSeq<'a>(&'a [&'a str]);

    #[cfg(feature = "alloc")]
    impl<'de> de::SeqAccess<'de> for StrSliceSeq<'de> {
        type Error = MockErr;

        fn next_element_seed<T: de::DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            let Some((head, tail)) = self.0.split_first() else {
                return Ok(None);
            };
            self.0 = tail;
            seed.deserialize(MockDeserializer(MockVal::Str(head)))
                .map(Some)
        }
    }

    struct MockDeserializer<'de>(MockVal<'de>);

    impl<'de> Deserializer<'de> for MockDeserializer<'de> {
        type Error = MockErr;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            match self.0 {
                MockVal::I32(v) => visitor.visit_i32(v),
                MockVal::F32(v) => visitor.visit_f32(v),
                MockVal::Str(s) => visitor.visit_borrowed_str(s),
                MockVal::Bytes(b) => visitor.visit_borrowed_bytes(b),
                #[cfg(feature = "alloc")]
                MockVal::StrSeq(items) => visitor.visit_seq(StrSliceSeq(items)),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    struct NoDebugStr<'a>(&'a str);
    impl IsBase for NoDebugStr<'_> {}
    // SAFETY: Exposes only the immutable underlying `str` slice view.
    unsafe impl HasView for NoDebugStr<'_> {
        type View = str;
        fn view(&self) -> &str {
            self.0
        }
    }
    impl<'de> Deserialize<'de> for NoDebugStr<'de> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            <&'de str>::deserialize(deserializer).map(Self)
        }
    }

    #[test]
    fn transparent_serialize_and_checked_deserialize_work_in_no_std() {
        let pos: Subset<Gt0, i32> = Subset::try_from_val(42_i32).expect("42 > 0");
        assert_eq!(pos.serialize(MockSerializer), Ok(OwnedMock::I32(42)));

        let nested: Subset<IsEven, Subset<Gt0, i32>> =
            Subset::try_from_val(pos).expect("42 is even");
        assert_eq!(nested.serialize(MockSerializer), Ok(OwnedMock::I32(42)));

        let de_ok: Subset<IsEven, Subset<Gt0, i32>> =
            Deserialize::deserialize(MockDeserializer(MockVal::I32(8))).expect("8 > 0 && even");
        assert_eq!(*de_ok.as_base(), 8);

        let err_inner =
            Subset::<IsEven, Subset<Gt0, i32>>::deserialize(MockDeserializer(MockVal::I32(-2)))
                .expect_err("-2 <= 0");
        assert!(err_inner.0.contains("Le0"));

        let err_outer =
            Subset::<IsEven, Subset<Gt0, i32>>::deserialize(MockDeserializer(MockVal::I32(7)))
                .expect_err("7 is odd");
        assert!(err_outer.0.contains("IsOdd"));

        // Three-tier floats: tier-by-tier validation of `-0.0` / `NaN` / `+inf` / `2.5` / `3.0`.
        let canon_inf: CanonicalF32 =
            Deserialize::deserialize(MockDeserializer(MockVal::F32(f32::INFINITY)))
                .expect("+inf is canonical");
        assert_eq!(
            canon_inf.serialize(MockSerializer),
            Ok(OwnedMock::F32(f32::INFINITY.to_bits()))
        );
        assert!(CanonicalF32::deserialize(MockDeserializer(MockVal::F32(-0.0))).is_err());
        assert!(CanonicalF32::deserialize(MockDeserializer(MockVal::F32(f32::NAN))).is_err());
        assert!(RationalF32::deserialize(MockDeserializer(MockVal::F32(f32::INFINITY))).is_err());
        assert!(IntegerF32::deserialize(MockDeserializer(MockVal::F32(2.5))).is_err());
        let int_three: IntegerF32 =
            Deserialize::deserialize(MockDeserializer(MockVal::F32(3.0))).expect("3.0 is int");
        assert_eq!(*int_three.as_base(), 3.0_f32);
    }

    #[test]
    fn zero_copy_borrowed_dst_and_no_debug_deserialize_work() {
        type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;

        // 1. Zero-copy borrowing via by-value `Subset<IsNonEmpty, &'de str>`.
        let raw_str = "fy-refine";
        let sub_val_ref: Subset<IsNonEmpty, &str> =
            Deserialize::deserialize(MockDeserializer(MockVal::Str(raw_str))).expect("non-empty");
        assert_eq!(sub_val_ref.as_inner().as_ptr(), raw_str.as_ptr());
        assert_eq!(
            sub_val_ref.serialize(MockSerializer),
            Ok(OwnedMock::Str(String::from("fy-refine")))
        );

        // 2. Direct borrowed DST `&'de Subset<IsNonEmpty, str>` and multi-layer nested zero-copy deserialization.
        let sub_dst_str: &Subset<IsNonEmpty, str> =
            Deserialize::deserialize(MockDeserializer(MockVal::Str(raw_str))).expect("non-empty");
        assert_eq!(sub_dst_str.as_inner().as_ptr(), raw_str.as_ptr());
        assert_eq!(
            sub_dst_str.serialize(MockSerializer),
            Ok(OwnedMock::Str(String::from("fy-refine")))
        );
        assert!(
            <&Subset<IsNonEmpty, str>>::deserialize(MockDeserializer(MockVal::Str(""))).is_err()
        );

        let nested_dst: &Subset<LenGt2, Subset<IsNonEmpty, str>> =
            Deserialize::deserialize(MockDeserializer(MockVal::Str(raw_str))).expect("len 9 > 2");
        assert_eq!(nested_dst.as_base().as_ptr(), raw_str.as_ptr());
        assert!(
            <&Subset<LenGt2, Subset<IsNonEmpty, str>>>::deserialize(MockDeserializer(
                MockVal::Str("ab")
            ))
            .is_err()
        );

        // 3. Zero-copy byte slice `&'de Subset<IsNonEmpty, [u8]>`.
        let raw_bytes: &[u8] = b"\x01\x02\x03";
        let sub_dst_bytes: &Subset<IsNonEmpty, [u8]> =
            Deserialize::deserialize(MockDeserializer(MockVal::Bytes(raw_bytes)))
                .expect("non-empty bytes");
        assert_eq!(sub_dst_bytes.as_inner().as_ptr(), raw_bytes.as_ptr());
        assert!(
            <&Subset<IsNonEmpty, [u8]>>::deserialize(MockDeserializer(MockVal::Bytes(&[])))
                .is_err()
        );

        // 4. Carriers without `Debug` seamlessly support `Deserialize` (via `CheckErr`'s `Display` without `T: Debug`).
        let Ok(nd_ok) = Subset::<IsNonEmpty, NoDebugStr<'_>>::deserialize(MockDeserializer(
            MockVal::Str(raw_str),
        )) else {
            panic!("non-empty NoDebugStr");
        };
        assert_eq!(nd_ok.as_inner().0.as_ptr(), raw_str.as_ptr());
        let Err(nd_err) =
            Subset::<IsNonEmpty, NoDebugStr<'_>>::deserialize(MockDeserializer(MockVal::Str("")))
        else {
            panic!("empty NoDebugStr must fail");
        };
        assert!(nd_err.0.contains("IsEmpty"));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn boxed_dst_and_nested_drop_slice_deserialize_work() {
        type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;
        type LenGt3 = Then<Len, ByRef<GtConst<Const<Usize<3>>>>>;
        type LenGt4 = Then<Len, ByRef<GtConst<Const<Usize<4>>>>>;
        type BoxStr3 = alloc::boxed::Box<Subset<LenGt3, Subset<LenGt2, Subset<IsNonEmpty, str>>>>;
        type BoxStr4 = alloc::boxed::Box<
            Subset<LenGt4, Subset<LenGt3, Subset<LenGt2, Subset<IsNonEmpty, str>>>>,
        >;
        type BoxSlice3 =
            alloc::boxed::Box<Subset<LenGt3, Subset<LenGt2, Subset<IsNonEmpty, [String]>>>>;
        type BoxSlice4 = alloc::boxed::Box<
            Subset<LenGt4, Subset<LenGt3, Subset<LenGt2, Subset<IsNonEmpty, [String]>>>>,
        >;
        let raw_str = "fy-refine";

        let boxed_ok: alloc::boxed::Box<Subset<IsNonEmpty, str>> =
            Deserialize::deserialize(MockDeserializer(MockVal::Str(raw_str)))
                .expect("non-empty Box<Subset<IsNonEmpty, str>>");
        assert_eq!(boxed_ok.as_inner(), "fy-refine");
        assert!(
            <alloc::boxed::Box<Subset<IsNonEmpty, str>>>::deserialize(MockDeserializer(
                MockVal::Str("")
            ))
            .is_err()
        );

        let nested_box_str: alloc::boxed::Box<Subset<LenGt2, Subset<IsNonEmpty, str>>> =
            Deserialize::deserialize(MockDeserializer(MockVal::Str(raw_str)))
                .expect("nested Box<Subset<LenGt2, Subset<IsNonEmpty, str>>>");
        assert_eq!(nested_box_str.as_base(), "fy-refine");
        assert!(
            <alloc::boxed::Box<Subset<LenGt2, Subset<IsNonEmpty, str>>>>::deserialize(
                MockDeserializer(MockVal::Str(""))
            )
            .is_err()
        );
        assert!(
            <alloc::boxed::Box<Subset<LenGt2, Subset<IsNonEmpty, str>>>>::deserialize(
                MockDeserializer(MockVal::Str("ab"))
            )
            .is_err()
        );

        // `Box<Subset<..., [String]>>` with non-`Copy` heap elements: covers both success and safe deallocation of the entire `[String]` on outer failure.
        let ok_items = ["alpha", "beta", "gamma"];
        let short_items = ["only-one"];
        let empty_items: [&str; 0] = [];
        let boxed_slice_ok: alloc::boxed::Box<Subset<IsNonEmpty, [String]>> =
            Deserialize::deserialize(MockDeserializer(MockVal::StrSeq(&ok_items)))
                .expect("non-empty Box<[String]>");
        assert_eq!(boxed_slice_ok.as_inner().len(), 3);
        assert_eq!(boxed_slice_ok.as_inner()[0], "alpha");
        assert!(
            <alloc::boxed::Box<Subset<IsNonEmpty, [String]>>>::deserialize(MockDeserializer(
                MockVal::StrSeq(&empty_items)
            ))
            .is_err()
        );

        let nested_slice_ok: alloc::boxed::Box<Subset<LenGt2, Subset<IsNonEmpty, [String]>>> =
            Deserialize::deserialize(MockDeserializer(MockVal::StrSeq(&ok_items)))
                .expect("len 3 > 2");
        assert_eq!(nested_slice_ok.as_base().len(), 3);
        // Inner passes while outer fails: must cleanly drop the newly allocated `Box<Subset<IsNonEmpty, [String]>>` (verified leak/UB-free under Miri).
        assert!(
            <alloc::boxed::Box<Subset<LenGt2, Subset<IsNonEmpty, [String]>>>>::deserialize(
                MockDeserializer(MockVal::StrSeq(&short_items))
            )
            .is_err()
        );

        // 3-layer and 4-layer nested `Box<Subset<..., str>>` / `Box<Subset<..., [String]>>` success and layer-by-layer failure cleanup.
        let b3_ok: BoxStr3 =
            Deserialize::deserialize(MockDeserializer(MockVal::Str("abcd"))).expect("len 4 > 3");
        assert_eq!(b3_ok.as_base(), "abcd");
        assert!(BoxStr3::deserialize(MockDeserializer(MockVal::Str("abc"))).is_err());

        let b4_ok: BoxStr4 =
            Deserialize::deserialize(MockDeserializer(MockVal::Str("abcde"))).expect("len 5 > 4");
        assert_eq!(b4_ok.as_base(), "abcde");
        assert!(BoxStr4::deserialize(MockDeserializer(MockVal::Str("abcd"))).is_err());

        let four_items = ["a", "b", "c", "d"];
        let five_items = ["a", "b", "c", "d", "e"];
        let s3_ok: BoxSlice3 =
            Deserialize::deserialize(MockDeserializer(MockVal::StrSeq(&four_items)))
                .expect("len 4 > 3");
        assert_eq!(s3_ok.as_base().len(), 4);
        assert!(BoxSlice3::deserialize(MockDeserializer(MockVal::StrSeq(&ok_items))).is_err());

        let s4_ok: BoxSlice4 =
            Deserialize::deserialize(MockDeserializer(MockVal::StrSeq(&five_items)))
                .expect("len 5 > 4");
        assert_eq!(s4_ok.as_base().len(), 5);
        assert!(BoxSlice4::deserialize(MockDeserializer(MockVal::StrSeq(&four_items))).is_err());
    }
}
