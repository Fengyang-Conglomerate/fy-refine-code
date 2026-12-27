//! Unit tests for procedural macro diagnostics, visibility intersection lattice, keyword-safe
//! identifier escaping, and recursive `Self` substitution.
//!
//! Directly asserts exact compile-error messages and edge-case transformations at the `syn` AST
//! level rather than relying solely on black-box `compile_fail` tests.

use quote::ToTokens;
use syn::{DeriveInput, Type, Visibility, WhereClause, parse_quote};

use crate::attr::{ContainerAttrs, MemberAttrs, reject_packed_repr};
use crate::pure_traits::{
    expand_pure_clone, expand_pure_drop, expand_pure_eq, expand_pure_hash, expand_pure_ord,
};
use crate::pure_view;
use crate::util::{
    CrossGenerics, GenericParamNames, child_module_vis, effective_field_vis, generics_for_view,
    grandchild_module_vis, is_tuple_field_vis_exposed, path_contains_self_assoc,
    replace_self_in_type_with_where, resolve_module_ident, resolve_view_ident, to_snake_case_ident,
    to_upper_camel_ident, type_mentions_type_or_const_param,
};

fn vis_str(v: &Visibility) -> String {
    v.to_token_stream().to_string()
}

#[test]
fn container_attr_diagnostics_are_precise() {
    // 1. Duplicate container attributes and invalid options
    let dup_crate: DeriveInput = parse_quote! {
        #[refine(crate = ::a, crate = ::b)]
        struct S { x: u8 }
    };
    let err = ContainerAttrs::parse(&dup_crate.attrs)
        .err()
        .expect("duplicate crate");
    assert!(
        err.to_string()
            .contains("duplicate `#[refine(crate = ...)]`")
    );

    let dup_view: DeriveInput = parse_quote! {
        #[refine(view = V1)]
        #[refine(view = V2)]
        struct S { x: u8 }
    };
    assert!(
        ContainerAttrs::parse(&dup_view.attrs)
            .err()
            .expect("duplicate view")
            .to_string()
            .contains("duplicate `#[refine(view = ...)]`")
    );

    let dup_mod: DeriveInput = parse_quote! {
        #[refine(module = m1, module = m2)]
        struct S { x: u8 }
    };
    assert!(
        ContainerAttrs::parse(&dup_mod.attrs)
            .err()
            .expect("duplicate module")
            .to_string()
            .contains("duplicate `#[refine(module = ...)]`")
    );

    let dup_no_by_val: DeriveInput = parse_quote! {
        #[refine(no_by_val, no_by_val)]
        enum E { A }
    };
    assert!(
        ContainerAttrs::parse(&dup_no_by_val.attrs)
            .err()
            .expect("duplicate no_by_val")
            .to_string()
            .contains("duplicate `#[refine(no_by_val)]`")
    );

    let bad_opt: DeriveInput = parse_quote! {
        #[refine(unknown_key)]
        struct S { x: u8 }
    };
    assert!(
        ContainerAttrs::parse(&bad_opt.attrs)
            .err()
            .expect("unknown option")
            .to_string()
            .contains("unsupported container `#[refine(...)]` option")
    );

    // 2. Container kind mismatches: `no_by_val` on structs, `module` on tuple/unit structs
    let struct_no_by_val: DeriveInput = parse_quote! {
        #[refine(no_by_val)]
        struct S { x: u8 }
    };
    assert!(
        pure_view::expand(&struct_no_by_val)
            .unwrap_err()
            .to_string()
            .contains("only supported on enums")
    );

    let tuple_mod: DeriveInput = parse_quote! {
        #[refine(module = my_mod)]
        struct T(u8);
    };
    assert!(
        pure_view::expand(&tuple_mod)
            .unwrap_err()
            .to_string()
            .contains("only supported on named structs and enums")
    );
}

#[test]
fn repr_packed_and_member_attr_diagnostics_are_precise() {
    // 1. Reject `#[repr(packed)]` and `#[repr(C, packed(2))]`, and propagate malformed `#[repr]`
    //    syntax errors
    let packed: DeriveInput = parse_quote! {
        #[repr(C, packed(2))]
        struct P { a: u8, b: u32 }
    };
    assert!(
        reject_packed_repr(&packed.attrs, "PureView")
            .unwrap_err()
            .to_string()
            .contains("does not support `#[repr(packed)]`")
    );

    let malformed_repr: DeriveInput = parse_quote! {
        #[repr(123)]
        struct BadRepr { a: u8 }
    };
    assert!(reject_packed_repr(&malformed_repr.attrs, "PureView").is_err());

    // 2. Duplicate `opaque` and invalid options on fields/variants
    let dup_opaque: syn::Field = parse_quote! {
        #[refine(opaque, opaque)]
        x: u8
    };
    assert!(
        MemberAttrs::parse(&dup_opaque.attrs)
            .unwrap_err()
            .to_string()
            .contains("duplicate `#[refine(opaque)]`")
    );

    let bad_member: syn::Field = parse_quote! {
        #[refine(view = X)]
        x: u8
    };
    assert!(
        MemberAttrs::parse(&bad_member.attrs)
            .unwrap_err()
            .to_string()
            .contains("unsupported field/variant `#[refine(...)]` option")
    );
}

#[test]
fn union_and_name_collision_diagnostics_are_precise() {
    // 1. All 6 derive macros explicitly reject unions
    let u_in: DeriveInput = parse_quote! {
        union U { a: u8, b: u16 }
    };
    for (res, name) in [
        (pure_view::expand(&u_in), "PureView"),
        (expand_pure_drop(&u_in), "PureDrop"),
        (expand_pure_clone(&u_in), "PureClone"),
        (expand_pure_eq(&u_in), "PureEq"),
        (expand_pure_ord(&u_in), "PureOrd"),
        (expand_pure_hash(&u_in), "PureHash"),
    ] {
        let msg = res.unwrap_err().to_string();
        assert!(msg.contains("does not support unions"), "{name}: {msg}");
    }

    // 2. Collisions: view vs. container, module vs. container, and module vs. view
    let c_ident: syn::Ident = parse_quote!(Foo);
    assert!(
        resolve_view_ident(&c_ident, Some(&parse_quote!(Foo)))
            .unwrap_err()
            .to_string()
            .contains("collides with type")
    );
    let view_ident: syn::Ident = parse_quote!(FooView);
    assert!(
        resolve_module_ident(&c_ident, &view_ident, Some(&parse_quote!(Foo)))
            .unwrap_err()
            .to_string()
            .contains("collides with type")
    );
    assert!(
        resolve_module_ident(&c_ident, &view_ident, Some(&parse_quote!(FooView)))
            .unwrap_err()
            .to_string()
            .contains("collides with view")
    );

    // 3. Internal enum collisions: variant named `Enum`, collision with `<Variant>View`, and
    //    collision with `<Variant>Fields`
    let enum_reserved: DeriveInput = parse_quote! {
        enum Bad { Enum, Other }
    };
    assert!(
        pure_view::expand(&enum_reserved)
            .unwrap_err()
            .to_string()
            .contains("`Enum`")
    );

    let enum_view_col: DeriveInput = parse_quote! {
        enum Bad {
            Move { x: u8 },
            MoveView,
        }
    };
    assert!(
        pure_view::expand(&enum_view_col)
            .unwrap_err()
            .to_string()
            .contains("MoveView")
    );

    let enum_fields_col: DeriveInput = parse_quote! {
        enum Bad {
            Move { x: u8 },
            MoveFields,
        }
    };
    assert!(
        pure_view::expand(&enum_fields_col)
            .unwrap_err()
            .to_string()
            .contains("MoveFields")
    );

    // 4. Struct named-field `UpperCamelCase` collision (`foo_bar` vs. `foo__bar`)
    let struct_field_col: DeriveInput = parse_quote! {
        struct Bad { foo_bar: u8, foo__bar: u8 }
    };
    assert!(
        pure_view::expand(&struct_field_col)
            .unwrap_err()
            .to_string()
            .contains("FooBar")
    );
}

#[test]
fn ident_case_conversion_and_visibility_lattice_preserve_soundness() {
    // 1. Identifier case conversion and keyword-safe fallbacks
    assert_eq!(
        to_snake_case_ident(&parse_quote!(HTTPServer)).to_string(),
        "http_server"
    );
    assert_eq!(
        to_snake_case_ident(&parse_quote!(Type)).to_string(),
        "r#type"
    );
    assert_eq!(
        to_snake_case_ident(&parse_quote!(Super)).to_string(),
        "super_mod"
    );
    assert_eq!(to_snake_case_ident(&parse_quote!(_0x)).to_string(), "_0x");
    assert_eq!(
        to_upper_camel_ident(&parse_quote!(_0)).to_string(),
        "Field0"
    );
    assert_eq!(
        to_upper_camel_ident(&parse_quote!(_self)).to_string(),
        "SelfField"
    );
    assert_eq!(
        to_upper_camel_ident(&parse_quote!(match_arm)).to_string(),
        "MatchArm"
    );

    // 2. Visibility intersection lattice: never widen private or narrower restricted fields
    let v_pub: Visibility = parse_quote!(pub);
    let v_priv: Visibility = Visibility::Inherited;
    let v_crate: Visibility = parse_quote!(pub(crate));
    let v_self: Visibility = parse_quote!(pub(self));
    let v_super: Visibility = parse_quote!(pub(super));
    let v_super2: Visibility = parse_quote!(pub(in super::super));
    let v_mod_alpha: Visibility = parse_quote!(pub(in crate::a));
    let v_mod_deep: Visibility = parse_quote!(pub(in crate::a::b));
    let v_mod_beta: Visibility = parse_quote!(pub(in crate::b));

    assert_eq!(vis_str(&effective_field_vis(&v_pub, &v_self)), "");
    assert_eq!(vis_str(&effective_field_vis(&v_crate, &v_self)), "");
    assert_eq!(vis_str(&effective_field_vis(&v_self, &v_crate)), "");
    assert_eq!(
        vis_str(&effective_field_vis(&v_super, &v_crate)),
        vis_str(&v_super)
    );
    assert_eq!(
        vis_str(&effective_field_vis(&v_crate, &v_super)),
        vis_str(&v_super)
    );
    assert_eq!(
        vis_str(&effective_field_vis(&v_super, &v_super2)),
        vis_str(&v_super)
    );
    assert_eq!(
        vis_str(&effective_field_vis(&v_super2, &v_super)),
        vis_str(&v_super)
    );
    assert_eq!(
        vis_str(&effective_field_vis(&v_mod_alpha, &v_mod_deep)),
        vis_str(&v_mod_deep)
    );
    assert_eq!(
        vis_str(&effective_field_vis(&v_mod_deep, &v_mod_alpha)),
        vis_str(&v_mod_deep)
    );
    assert_eq!(vis_str(&effective_field_vis(&v_mod_alpha, &v_mod_beta)), "");
    assert_eq!(vis_str(&effective_field_vis(&v_mod_alpha, &v_super)), "");

    // Tuple field visibility exposure check
    assert!(is_tuple_field_vis_exposed(&v_self, &v_priv));
    assert!(!is_tuple_field_vis_exposed(&v_crate, &v_priv));
    assert!(is_tuple_field_vis_exposed(&v_self, &v_super));
    assert!(is_tuple_field_vis_exposed(&v_super, &v_crate));
    assert!(!is_tuple_field_vis_exposed(&v_super, &v_self));
    assert!(!is_tuple_field_vis_exposed(&v_crate, &v_super));
    assert!(is_tuple_field_vis_exposed(&v_super, &v_super2));
    assert!(!is_tuple_field_vis_exposed(&v_super2, &v_super));
    assert!(is_tuple_field_vis_exposed(&v_mod_deep, &v_mod_alpha));
    assert!(!is_tuple_field_vis_exposed(&v_mod_alpha, &v_mod_deep));
    assert!(!is_tuple_field_vis_exposed(&v_mod_alpha, &v_mod_beta));
    assert!(is_tuple_field_vis_exposed(&v_mod_alpha, &v_mod_alpha));

    // Child / grandchild module visibility adaptation
    assert_eq!(vis_str(&child_module_vis(&v_self)), "pub (super)");
    assert_eq!(
        vis_str(&child_module_vis(&v_mod_alpha)),
        vis_str(&v_mod_alpha)
    );
    let v_self_sub: Visibility = parse_quote!(pub(in self::sub));
    assert_eq!(
        vis_str(&child_module_vis(&v_self_sub)),
        "pub (in super :: sub)"
    );
    assert_eq!(
        vis_str(&grandchild_module_vis(&v_priv)),
        "pub (in super :: super)"
    );
}

#[test]
fn self_replacement_cycle_guard_and_param_finder_handle_edge_asts() {
    let self_ty: Type = parse_quote!(Node<T>);

    // 1. Cyclic `where Self: Trait<Self::Other>` never overflows the stack and falls back to
    //    unqualified `<Node<T>>::Item`
    let cyclic_wc: WhereClause = parse_quote!(where Self: Trait<Self::Other>);
    let ty_assoc: Type = parse_quote!(Self::Item);
    let replaced_cyclic = replace_self_in_type_with_where(&ty_assoc, &self_ty, Some(&cyclic_wc));
    assert_eq!(
        replaced_cyclic.to_token_stream().to_string(),
        "< Node < T > > :: Item"
    );

    // 2. Unique trait with associated equality binding `Trait<u8, Extra = i32>` strips the
    //    equality binding, while skipping HRTBs and multi-trait ambiguity
    let with_binding: WhereClause = parse_quote!(where Self: Clone + MyTrait<u8, Extra = i32>);
    let replaced_qualified =
        replace_self_in_type_with_where(&ty_assoc, &self_ty, Some(&with_binding));
    assert_eq!(
        replaced_qualified.to_token_stream().to_string(),
        "< Node < T > as MyTrait < u8 > > :: Item"
    );

    let multi_trait: WhereClause = parse_quote!(where Self: TraitA + TraitB);
    let replaced_ambig = replace_self_in_type_with_where(&ty_assoc, &self_ty, Some(&multi_trait));
    assert_eq!(
        replaced_ambig.to_token_stream().to_string(),
        "< Node < T > > :: Item"
    );

    let hrtb_only: WhereClause = parse_quote!(where Self: for<'a> Borrow<'a>);
    let replaced_hrtb = replace_self_in_type_with_where(&ty_assoc, &self_ty, Some(&hrtb_only));
    assert_eq!(
        replaced_hrtb.to_token_stream().to_string(),
        "< Node < T > > :: Item"
    );

    // 3. `generics_for_view` replaces `Self` across inline type bounds, const param types, and
    //    `where` clauses
    let input: DeriveInput = parse_quote! {
        struct Node<T: From<Self>, const N: usize = 4>
        where
            Self: MyTrait<Self>,
        {
            x: T,
        }
    };
    let resolved = generics_for_view(&input.generics, &parse_quote!(Node<T, N>));
    let resolved_str = resolved.to_token_stream().to_string();
    assert!(!resolved_str.contains("Self"));
    assert!(!resolved_str.contains("= 4"));

    // 4. `SelfTypeReplacer` also covers `Self` and `Self::Assoc` inside `Type::Macro` /
    //    `Expr::Macro`
    let macro_ty: Type = parse_quote!(id_ty!(Option<Box<Self>>));
    let replaced_macro = replace_self_in_type_with_where(&macro_ty, &self_ty, None);
    let replaced_macro_str = replaced_macro.to_token_stream().to_string();
    assert!(!replaced_macro_str.contains("Self"));
    assert!(replaced_macro_str.contains("Node < T >"));

    let macro_assoc: Type = parse_quote!(id_ty!(Self::Item));
    let replaced_macro_assoc =
        replace_self_in_type_with_where(&macro_assoc, &self_ty, Some(&with_binding));
    assert_eq!(
        replaced_macro_assoc.to_token_stream().to_string(),
        "id_ty ! (< Node < T > as MyTrait < u8 > > :: Item)"
    );
}

#[test]
fn path_contains_self_assoc_and_param_finder_cover_all_branches() {
    // 1. Exhaustive branch check for `path_contains_self_assoc` (covering all `TypePath` and
    //    `ExprPath` guards)
    assert!(path_contains_self_assoc(&parse_quote!(Trait<Self::Assoc>)));
    assert!(!path_contains_self_assoc(&parse_quote!(Trait<Self>)));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<::Self::Assoc>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<<Self as Other>::Assoc>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<Other::Assoc>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<Outer<Self::Assoc>>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<Self::A, Other>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<[u8; Self::N]>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(Trait<[u8; Self]>)));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<[u8; ::Self::N]>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<[u8; <Self as Other>::N]>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<[u8; Other::N]>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<[u8; 1 + Self::N]>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<[u8; Other::<Self::N>::M]>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<[u8; { 1 + Self::N }]>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<[u8; { Self::N + Other::M }]>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<[u8; { Self }]>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<[u8; { ::Self::N }]>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<[u8; { 1 + Other::N }]>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<[u8; { 1 + (Self::N) }]>
    )));
    assert!(path_contains_self_assoc(&parse_quote!(
        Trait<my_mac!(Self::Assoc)>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<my_mac!(Self : Assoc)>
    )));
    assert!(!path_contains_self_assoc(&parse_quote!(
        Trait<my_mac!(Other::Assoc)>
    )));
}

#[test]
fn param_finder_distinguishes_type_const_from_lifetime_only() {
    // `ParamFinder` defers only type/`const` parameters to `where`; concrete types with only
    // lifetimes are checked statically at the derive site
    let g_input: DeriveInput = parse_quote! {
        struct G<'a, T, const N: usize>(&'a [T; N]);
    };
    let names = GenericParamNames::from_generics(&g_input.generics);
    assert!(!type_mentions_type_or_const_param(
        &parse_quote!(&'a u8),
        &names
    ));
    assert!(!type_mentions_type_or_const_param(
        &parse_quote!(Cell<&'a u8>),
        &names
    ));
    assert!(type_mentions_type_or_const_param(
        &parse_quote!(&'a T),
        &names
    ));
    assert!(type_mentions_type_or_const_param(
        &parse_quote!([u8; N]),
        &names
    ));
    assert!(type_mentions_type_or_const_param(
        &parse_quote!(my_mac!(T)),
        &names
    ));
    assert!(!type_mentions_type_or_const_param(
        &parse_quote!(my_mac!('a)),
        &names
    ));
    assert!(!type_mentions_type_or_const_param(
        &parse_quote!(my_mac!('T)),
        &names
    ));
    assert!(!type_mentions_type_or_const_param(
        &parse_quote!(u32),
        &names
    ));
    assert!(!type_mentions_type_or_const_param(
        &Type::Verbatim(quote::quote!(&'a u8)),
        &names
    ));
    assert!(type_mentions_type_or_const_param(
        &Type::Verbatim(quote::quote!(Foo<{ N }>)),
        &names
    ));
    assert_eq!(names.fresh_lifetime("a").to_string(), "'a_1");
    assert_eq!(names.fresh_type_ident("T").to_string(), "T_1");
    assert_eq!(names.fresh_type_ident("N").to_string(), "N_1");
}

#[test]
fn cross_carrier_attr_diagnostics_are_precise() {
    let dup_cross: DeriveInput = parse_quote! {
        #[refine(cross_carrier, cross_carrier)]
        struct S<T> { x: T }
    };
    assert!(
        ContainerAttrs::parse(&dup_cross.attrs)
            .err()
            .expect("duplicate cross_carrier")
            .to_string()
            .contains("duplicate `#[refine(cross_carrier)]`")
    );

    let non_generic_cross: DeriveInput = parse_quote! {
        #[refine(cross_carrier)]
        struct Plain { x: u8 }
    };
    assert!(
        expand_pure_eq(&non_generic_cross)
            .unwrap_err()
            .to_string()
            .contains("requires at least one type or `const` generic parameter")
    );
    assert!(
        expand_pure_ord(&non_generic_cross)
            .unwrap_err()
            .to_string()
            .contains("requires at least one type or `const` generic parameter")
    );

    let lifetime_only_cross: DeriveInput = parse_quote! {
        #[refine(cross_carrier)]
        struct Borrowed<'a> { s: &'a str }
    };
    assert!(
        expand_pure_eq(&lifetime_only_cross)
            .unwrap_err()
            .to_string()
            .contains("requires at least one type or `const` generic parameter")
    );
    assert!(
        pure_view::expand(&non_generic_cross)
            .unwrap_err()
            .to_string()
            .contains("requires at least one type or `const` generic parameter")
    );
}

#[test]
fn cross_generics_renames_types_consts_shares_lifetimes_and_handles_collisions() {
    let input: DeriveInput = parse_quote! {
        struct S<'a, 'b, T: 'a, __FyRT, const N: usize, const __FY_R_N: usize>
        where
            'a: 'b,
            T: Clone,
        {
            a: &'a T,
            b: [u8; N],
        }
    };
    let cross = CrossGenerics::build(&input.generics);
    let combined = cross.combined_impl_params(&input.generics, &[quote::quote!(__FyL)]);
    let combined_str = combined.to_string();
    assert!(combined_str.contains("'a"));
    assert!(combined_str.contains("'b"));
    assert!(combined_str.contains("__FyRT1"));
    assert!(combined_str.contains("__FY_R_N_1"));

    let (renamed_macro, changed) =
        cross.rename_type(&parse_quote!(my_mac!(&'a T, [u8; N], foo::T, x.N)));
    assert!(changed);
    let renamed_str = renamed_macro.to_token_stream().to_string();
    assert!(renamed_str.contains("'a"));
    assert!(renamed_str.contains("__FyRT1"));
    assert!(renamed_str.contains("__FY_R_N_1"));
    assert!(renamed_str.contains("foo :: T"));
    assert!(renamed_str.contains("x . N"));

    let (_, unchanged_lit) = cross.rename_type(&parse_quote!(u32));
    assert!(!unchanged_lit);
    let (_, unchanged_ref) = cross.rename_type(&parse_quote!(&'a str));
    assert!(!unchanged_ref);

    let (renamed_verb, verb_changed) =
        cross.rename_type(&Type::Verbatim(quote::quote!(Pair<'a, T, { N }>)));
    assert!(verb_changed);
    assert!(
        renamed_verb
            .to_token_stream()
            .to_string()
            .contains("__FyRT1")
    );
}
