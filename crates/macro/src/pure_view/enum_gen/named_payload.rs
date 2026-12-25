//! Payload code generator for named-field enum variants:
//! - By-value named-field carrier `<Variant>Fields<...>` (implements `PureDrop` / `PureClone`;
//!   attaches idempotent `HasView` and `BaseEq`/`BaseOrd`/`BaseHash` only when the variant has zero
//!   `opaque` fields so `opaque` fields can never leak);
//! - Borrowed pure observation payload view `<Variant>View<'__fy_v, __FyV0: ?Sized, ...>`
//!   (containing only non-`opaque` fields, with all view, pure-function, comparison, and hash impls
//!   strictly constraining `__FyV_i: ?Sized + HasView<View = __FyV_i>`) and the second-level
//!   projection operator module `<variant_snake>_view`.

use std::collections::HashSet;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Error, Ident, Result, Type};

use crate::util::{strip_raw_ident, to_upper_camel_ident};

use super::EnumGenContext;

/// Generates in-module struct/accessor declarations for a named-field variant together with all
/// trait implementations hoisted to the host's sibling scope (depth 0).
#[allow(clippy::too_many_arguments)]
pub(super) fn gen_named_variant_payload_items(
    ctx: &EnumGenContext<'_>,
    v_ident: &Ident,
    all_fields: &[(&Ident, Type, bool)],
    variant_is_opaque: bool,
    has_any_opaque_field: bool,
    fields_ty_ident: &Ident,
    payload_view_ident: &Ident,
    payload_mod_ident: &Ident,
) -> Result<(TokenStream, TokenStream)> {
    let (mut mod_tokens, mut outer_impls) = gen_fields_carrier(
        ctx,
        v_ident,
        all_fields,
        has_any_opaque_field,
        fields_ty_ident,
    );
    if variant_is_opaque {
        return Ok((mod_tokens, outer_impls));
    }

    let visible_fields: Vec<&Ident> = all_fields
        .iter()
        .filter(|(_, _, is_opaque)| !*is_opaque)
        .map(|(f_ident, _, _)| *f_ident)
        .collect();
    if visible_fields.is_empty() {
        return Ok((mod_tokens, outer_impls));
    }

    let vis_generics: Vec<Ident> = (0..visible_fields.len())
        .map(|i| format_ident!("__FyV{i}"))
        .collect();

    let (view_mod, view_impls) = gen_payload_view_struct(
        ctx,
        v_ident,
        &visible_fields,
        &vis_generics,
        payload_view_ident,
    );
    mod_tokens.extend(view_mod);
    outer_impls.extend(view_impls);

    let (ops_mod, ops_impls) = gen_payload_view_ops(
        ctx,
        v_ident,
        &visible_fields,
        &vis_generics,
        payload_view_ident,
        payload_mod_ident,
    )?;
    mod_tokens.extend(ops_mod);
    outer_impls.extend(ops_impls);

    Ok((mod_tokens, outer_impls))
}

fn gen_fields_carrier(
    ctx: &EnumGenContext<'_>,
    v_ident: &Ident,
    all_fields: &[(&Ident, Type, bool)],
    has_any_opaque_field: bool,
    fields_ty_ident: &Ident,
) -> (TokenStream, TokenStream) {
    let enum_ident = ctx.enum_ident;
    let mod_ident = &ctx.mod_ident;
    let child_vis = &ctx.child_vis;
    let core_path = ctx.core_path;

    let all_generics: Vec<Ident> = (0..all_fields.len())
        .map(|i| format_ident!("__FyF{i}"))
        .collect();
    let field_idents: Vec<&Ident> = all_fields.iter().map(|(f_ident, _, _)| *f_ident).collect();
    let all_field_decls: Vec<TokenStream> = field_idents
        .iter()
        .zip(&all_generics)
        .map(|(f_ident, g)| {
            let f_doc = format!("Field `{f_ident}` of variant `{enum_ident}::{v_ident}`.");
            quote! {
                #[doc = #f_doc]
                #child_vis #f_ident: #g
            }
        })
        .collect();
    let fields_doc = if ctx.no_by_val {
        format!("Compile-time raw field payload carrier for variant `{enum_ident}::{v_ident}`.")
    } else {
        format!("By-value named-field payload struct for variant `{enum_ident}::{v_ident}`.")
    };

    let mod_decl = quote! {
        #[doc = #fields_doc]
        #[derive(
            ::core::fmt::Debug,
            ::core::clone::Clone,
            ::core::marker::Copy,
            ::core::cmp::PartialEq,
            ::core::cmp::Eq,
            ::core::cmp::PartialOrd,
            ::core::cmp::Ord,
            ::core::hash::Hash,
        )]
        #child_vis struct #fields_ty_ident<#(#all_generics),*> {
            #(#all_field_decls),*
        }
    };

    let mut outer_impls = quote! {
        // SAFETY: Drops each payload field in turn with no custom `Drop`; when all fields
        // implement `PureDrop`, dropping always terminates without side effects.
        #[allow(deprecated)]
        unsafe impl<#(#all_generics: #core_path::pure::ty::PureDrop),*>
            #core_path::pure::ty::PureDrop for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        {}

        // SAFETY: Derived `Clone` delegates field-by-field to `PureClone`, terminating without
        // side effects and preserving pure observation semantics.
        #[allow(deprecated)]
        unsafe impl<#(#all_generics: #core_path::pure::ty::PureClone),*>
            #core_path::pure::ty::PureClone for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        {}
    };

    if !has_any_opaque_field {
        outer_impls.extend(gen_fields_view_cmp_hash_impls(
            ctx,
            &field_idents,
            &all_generics,
            fields_ty_ident,
        ));
    }

    (mod_decl, outer_impls)
}

fn gen_fields_view_cmp_hash_impls(
    ctx: &EnumGenContext<'_>,
    field_idents: &[&Ident],
    all_generics: &[Ident],
    fields_ty_ident: &Ident,
) -> TokenStream {
    let mut out = gen_fields_view_eq_impls(ctx, field_idents, all_generics, fields_ty_ident);
    out.extend(gen_fields_ord_hash_impls(
        ctx,
        field_idents,
        all_generics,
        fields_ty_ident,
    ));
    out
}

fn gen_fields_view_eq_impls(
    ctx: &EnumGenContext<'_>,
    field_idents: &[&Ident],
    all_generics: &[Ident],
    fields_ty_ident: &Ident,
) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let core_path = ctx.core_path;
    let eq_checks: Vec<TokenStream> = field_idents
        .iter()
        .map(|f| {
            quote! {
                <Self as #core_path::pure::cmp::BaseEq<Self, __FyL, __FyR>>::__fy_macro_pure_eq_idempotent(
                    &__fy_l.#f,
                    &__fy_r.#f,
                )
            }
        })
        .collect();

    quote! {
        #[allow(deprecated)]
        impl<#(#all_generics),*> #core_path::pure::ty::IsBase
            for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        {}

        // SAFETY: This variant contains no `opaque` fields and every public field is constrained
        // by `HasView<View = Self>` (already an idempotent pure observation view), so the struct
        // has no interior mutability or hidden physical metadata and is safely an idempotent view.
        #[allow(deprecated)]
        unsafe impl<#(#all_generics: #core_path::pure::view::HasView<View = #all_generics>),*>
            #core_path::pure::view::HasView
            for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        {
            type View = Self;

            #[inline]
            fn view(&self) -> &Self {
                self
            }
        }

        // SAFETY: Compares fields via `PureEq` where each field is an idempotent pure observation
        // view, strictly matching derived `PartialEq` / `Eq`.
        #[allow(deprecated, unreachable_code)]
        unsafe impl<__FyL, __FyR, #(#all_generics),*>
            #core_path::pure::cmp::BaseEq<
                #mod_ident::#fields_ty_ident<#(#all_generics),*>,
                __FyL,
                __FyR,
            > for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        where
            __FyL: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<Base = Self>,
            __FyR: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<Base = Self>,
            #(#all_generics: #core_path::pure::view::HasView<View = #all_generics>
                + #core_path::pure::cmp::PureEq),*
        {
            #[inline]
            fn eq(lhs: &__FyL, rhs: &__FyR) -> ::core::primitive::bool {
                let __fy_l = <Self as #core_path::pure::cmp::BaseEq<
                    Self,
                    __FyL,
                    __FyR,
                >>::__fy_macro_as_base(lhs);
                let __fy_r = <Self as #core_path::pure::cmp::BaseEq<
                    Self,
                    __FyL,
                    __FyR,
                >>::__fy_macro_as_rbase(rhs);
                #(#eq_checks)&&*
            }
        }
    }
}

fn gen_fields_ord_hash_impls(
    ctx: &EnumGenContext<'_>,
    field_idents: &[&Ident],
    all_generics: &[Ident],
    fields_ty_ident: &Ident,
) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let core_path = ctx.core_path;
    let ord_stmts: Vec<TokenStream> = field_idents
        .iter()
        .map(|f| {
            quote! {
                match <Self as #core_path::pure::cmp::BaseOrd<Self, __FyL, __FyR>>::__fy_macro_pure_cmp_idempotent(
                    &__fy_l.#f,
                    &__fy_r.#f,
                ) {
                    ::core::cmp::Ordering::Equal => {}
                    __fy_ord => return __fy_ord,
                }
            }
        })
        .collect();
    let hash_stmts: Vec<TokenStream> = field_idents
        .iter()
        .map(|f| {
            quote! {
                <Self as #core_path::pure::hash::BaseHash<__FyC>>::__fy_macro_pure_hash_idempotent(
                    &__fy_v.#f,
                    state,
                );
            }
        })
        .collect();

    quote! {
        // SAFETY: Lexicographically compares fields via `PureOrd`, strictly matching `BaseEq` and
        // derived `PartialOrd` / `Ord`.
        #[allow(deprecated, unreachable_code)]
        unsafe impl<__FyL, __FyR, #(#all_generics),*>
            #core_path::pure::cmp::BaseOrd<
                #mod_ident::#fields_ty_ident<#(#all_generics),*>,
                __FyL,
                __FyR,
            > for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        where
            __FyL: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<Base = Self>,
            __FyR: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<Base = Self>,
            #(#all_generics: #core_path::pure::view::HasView<View = #all_generics>
                + #core_path::pure::cmp::PureOrd),*
        {
            #[inline]
            fn cmp(lhs: &__FyL, rhs: &__FyR) -> ::core::cmp::Ordering {
                let __fy_l = <Self as #core_path::pure::cmp::BaseOrd<
                    Self,
                    __FyL,
                    __FyR,
                >>::__fy_macro_ord_as_base(lhs);
                let __fy_r = <Self as #core_path::pure::cmp::BaseOrd<
                    Self,
                    __FyL,
                    __FyR,
                >>::__fy_macro_ord_as_rbase(rhs);
                #(#ord_stmts)*
                ::core::cmp::Ordering::Equal
            }
        }

        // SAFETY: Hashes each field via `PureHash` in strict congruence with `BaseEq` and with
        // the same call sequence as derived `Hash`.
        #[allow(deprecated, unreachable_code)]
        unsafe impl<__FyC, #(#all_generics),*>
            #core_path::pure::hash::BaseHash<__FyC>
            for #mod_ident::#fields_ty_ident<#(#all_generics),*>
        where
            __FyC: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<Base = Self>,
            #(#all_generics: #core_path::pure::view::HasView<View = #all_generics>
                + #core_path::pure::hash::PureHash),*
        {
            #[inline]
            fn hash<__FyH: ::core::hash::Hasher>(input: &__FyC, state: &mut __FyH) {
                let __fy_v = <Self as #core_path::pure::hash::BaseHash<
                    __FyC,
                >>::__fy_macro_hash_as_base(input);
                #(#hash_stmts)*
            }
        }
    }
}

fn gen_payload_view_struct(
    ctx: &EnumGenContext<'_>,
    v_ident: &Ident,
    visible_fields: &[&Ident],
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
) -> (TokenStream, TokenStream) {
    let ref_fns: Vec<Ident> = (0..visible_fields.len())
        .map(|i| format_ident!("__fy_ref_{i}"))
        .collect();
    let mod_decl = gen_payload_view_mod_decl(
        ctx,
        v_ident,
        visible_fields,
        vis_generics,
        payload_view_ident,
    );
    let mut outer_impls = gen_payload_view_core_impls(ctx, vis_generics, payload_view_ident);
    outer_impls.extend(gen_payload_view_eq_impls(
        ctx,
        &ref_fns,
        vis_generics,
        payload_view_ident,
    ));
    outer_impls.extend(gen_payload_view_ord_impls(
        ctx,
        &ref_fns,
        vis_generics,
        payload_view_ident,
    ));
    outer_impls.extend(gen_payload_view_hash_impls(
        ctx,
        &ref_fns,
        vis_generics,
        payload_view_ident,
    ));

    (mod_decl, outer_impls)
}

fn gen_payload_view_mod_decl(
    ctx: &EnumGenContext<'_>,
    v_ident: &Ident,
    visible_fields: &[&Ident],
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
) -> TokenStream {
    let enum_ident = ctx.enum_ident;
    let child_vis = &ctx.child_vis;

    let vis_field_decls: Vec<TokenStream> = visible_fields
        .iter()
        .zip(vis_generics)
        .map(|(f_ident, g)| quote!(#f_ident: &'__fy_v #g))
        .collect();
    let new_params: Vec<TokenStream> = vis_generics
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let arg = format_ident!("__fy_{i}");
            quote!(#arg: &'__fy_v #g)
        })
        .collect();
    let new_inits: Vec<TokenStream> = visible_fields
        .iter()
        .enumerate()
        .map(|(i, f_ident)| {
            let arg = format_ident!("__fy_{i}");
            quote!(#f_ident: #arg)
        })
        .collect();
    let field_accessors: Vec<TokenStream> = visible_fields
        .iter()
        .zip(vis_generics)
        .enumerate()
        .map(|(i, (f_ident, g))| {
            let into_fn = format_ident!("__fy_into_{i}");
            let ref_fn = format_ident!("__fy_ref_{i}");
            quote! {
                #[doc(hidden)]
                #[must_use]
                #[inline]
                pub(super) const fn #into_fn(self) -> &'__fy_v #g {
                    self.#f_ident
                }

                #[doc(hidden)]
                #[must_use]
                #[inline]
                pub(super) const fn #ref_fn(&self) -> &'__fy_v #g {
                    self.#f_ident
                }
            }
        })
        .collect();
    let view_doc =
        format!("Read-only pure observation payload view for variant `{enum_ident}::{v_ident}`.");
    let view_name_str = payload_view_ident.to_string();

    quote! {
        #[doc = #view_doc]
        #child_vis struct #payload_view_ident<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*> {
            #(#vis_field_decls),*
        }

        impl<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*> ::core::clone::Clone
            for #payload_view_ident<'__fy_v, #(#vis_generics),*>
        {
            #[inline]
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*> ::core::marker::Copy
            for #payload_view_ident<'__fy_v, #(#vis_generics),*>
        {}

        impl<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*>
            #payload_view_ident<'__fy_v, #(#vis_generics),*>
        {
            #[doc(hidden)]
            #[must_use]
            #[inline]
            pub(super) const fn __fy_new(#(#new_params),*) -> Self {
                Self {
                    #(#new_inits),*
                }
            }

            #(#field_accessors)*
        }

        impl<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*> ::core::fmt::Debug
            for #payload_view_ident<'__fy_v, #(#vis_generics),*>
        {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(#view_name_str)
            }
        }
    }
}

fn gen_payload_view_core_impls(
    ctx: &EnumGenContext<'_>,
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let core_path = ctx.core_path;
    quote! {
        #[allow(deprecated)]
        impl<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*> #core_path::pure::ty::IsBase
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        {}

        // SAFETY: Holds only shared references to idempotent canonical pure observation views of
        // non-`opaque` fields (enforcing `HasView<View = Self>`), blocking uncertified
        // interior-mutable types from construction or forwarding and acting as an idempotent view.
        #[allow(deprecated)]
        unsafe impl<
            '__fy_v,
            #(#vis_generics: ?::core::marker::Sized + #core_path::pure::view::HasView<View = #vis_generics>),*
        > #core_path::pure::view::HasView
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        {
            type View = Self;

            #[inline]
            fn view(&self) -> &Self {
                self
            }
        }

        // SAFETY: Contains only shared references `&'__fy_v`, so dropping is a no-op that always
        // terminates without side effects.
        #[allow(deprecated)]
        unsafe impl<'__fy_v, #(#vis_generics: ?::core::marker::Sized),*>
            #core_path::pure::ty::PureDrop
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        {}

        // SAFETY: `Clone` is a bitwise copy of shared references (`Copy`) and all generic fields
        // are idempotent pure observation views, terminating without side effects and preserving
        // pure observation semantics.
        #[allow(deprecated)]
        unsafe impl<
            '__fy_v,
            #(#vis_generics: ?::core::marker::Sized + #core_path::pure::view::HasView<View = #vis_generics>),*
        > #core_path::pure::ty::PureClone
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        {}
    }
}

fn gen_payload_view_eq_impls(
    ctx: &EnumGenContext<'_>,
    ref_fns: &[Ident],
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let core_path = ctx.core_path;
    let eq_checks: Vec<TokenStream> = ref_fns
        .iter()
        .map(|rf| {
            quote! {
                <Self as #core_path::pure::cmp::BaseEq<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    __FyL,
                    __FyR,
                >>::__fy_macro_pure_eq_idempotent(__fy_l.#rf(), __fy_r.#rf())
            }
        })
        .collect();

    quote! {
        // SAFETY: Compares non-`opaque` fields via `PureEq`, supporting symmetric comparison
        // across distinct borrow lifetimes and strictly matching `PartialEq` / `Eq` below.
        #[allow(deprecated, unreachable_code)]
        unsafe impl<'__fy_lv, '__fy_rv, __FyL, __FyR, #(#vis_generics),*>
            #core_path::pure::cmp::BaseEq<
                #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                __FyL,
                __FyR,
            > for #mod_ident::#payload_view_ident<'__fy_lv, #(#vis_generics),*>
        where
            __FyL: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<
                    Base = #mod_ident::#payload_view_ident<'__fy_lv, #(#vis_generics),*>,
                >,
            __FyR: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<
                    Base = #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                >,
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::cmp::PureEq),*
        {
            #[inline]
            fn eq(lhs: &__FyL, rhs: &__FyR) -> ::core::primitive::bool {
                let __fy_l = <Self as #core_path::pure::cmp::BaseEq<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    __FyL,
                    __FyR,
                >>::__fy_macro_as_base(lhs);
                let __fy_r = <Self as #core_path::pure::cmp::BaseEq<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    __FyL,
                    __FyR,
                >>::__fy_macro_as_rbase(rhs);
                #(#eq_checks)&&*
            }
        }

        #[allow(deprecated)]
        impl<'__fy_lv, '__fy_rv, #(#vis_generics),*>
            ::core::cmp::PartialEq<#mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>>
            for #mod_ident::#payload_view_ident<'__fy_lv, #(#vis_generics),*>
        where
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::cmp::PureEq),*
        {
            #[inline]
            fn eq(
                &self,
                other: &#mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
            ) -> ::core::primitive::bool {
                <Self as #core_path::pure::cmp::BaseEq<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    Self,
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                >>::eq(self, other)
            }
        }

        #[allow(deprecated)]
        impl<'__fy_v, #(#vis_generics),*> ::core::cmp::Eq
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        where
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::cmp::PureEq),*
        {}
    }
}

fn gen_payload_view_ord_impls(
    ctx: &EnumGenContext<'_>,
    ref_fns: &[Ident],
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let core_path = ctx.core_path;
    let ord_stmts: Vec<TokenStream> = ref_fns
        .iter()
        .map(|rf| {
            quote! {
                match <Self as #core_path::pure::cmp::BaseOrd<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    __FyL,
                    __FyR,
                >>::__fy_macro_pure_cmp_idempotent(__fy_l.#rf(), __fy_r.#rf()) {
                    ::core::cmp::Ordering::Equal => {}
                    __fy_ord => return __fy_ord,
                }
            }
        })
        .collect();

    quote! {
        // SAFETY: Lexicographically compares non-`opaque` fields via `PureOrd`, strictly matching
        // `BaseEq` and `PartialOrd` / `Ord` below.
        #[allow(deprecated, unreachable_code)]
        unsafe impl<'__fy_lv, '__fy_rv, __FyL, __FyR, #(#vis_generics),*>
            #core_path::pure::cmp::BaseOrd<
                #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                __FyL,
                __FyR,
            > for #mod_ident::#payload_view_ident<'__fy_lv, #(#vis_generics),*>
        where
            __FyL: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<
                    Base = #mod_ident::#payload_view_ident<'__fy_lv, #(#vis_generics),*>,
                >,
            __FyR: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<
                    Base = #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                >,
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::cmp::PureOrd),*
        {
            #[inline]
            fn cmp(lhs: &__FyL, rhs: &__FyR) -> ::core::cmp::Ordering {
                let __fy_l = <Self as #core_path::pure::cmp::BaseOrd<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    __FyL,
                    __FyR,
                >>::__fy_macro_ord_as_base(lhs);
                let __fy_r = <Self as #core_path::pure::cmp::BaseOrd<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    __FyL,
                    __FyR,
                >>::__fy_macro_ord_as_rbase(rhs);
                #(#ord_stmts)*
                ::core::cmp::Ordering::Equal
            }
        }

        #[allow(deprecated)]
        impl<'__fy_lv, '__fy_rv, #(#vis_generics),*>
            ::core::cmp::PartialOrd<#mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>>
            for #mod_ident::#payload_view_ident<'__fy_lv, #(#vis_generics),*>
        where
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::cmp::PureOrd),*
        {
            #[inline]
            fn partial_cmp(
                &self,
                other: &#mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
            ) -> ::core::option::Option<::core::cmp::Ordering> {
                ::core::option::Option::Some(<Self as #core_path::pure::cmp::BaseOrd<
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                    Self,
                    #mod_ident::#payload_view_ident<'__fy_rv, #(#vis_generics),*>,
                >>::cmp(self, other))
            }
        }

        #[allow(deprecated)]
        impl<'__fy_v, #(#vis_generics),*> ::core::cmp::Ord
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        where
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::cmp::PureOrd),*
        {
            #[inline]
            fn cmp(&self, other: &Self) -> ::core::cmp::Ordering {
                <Self as #core_path::pure::cmp::BaseOrd<Self, Self, Self>>::cmp(self, other)
            }
        }
    }
}

fn gen_payload_view_hash_impls(
    ctx: &EnumGenContext<'_>,
    ref_fns: &[Ident],
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let core_path = ctx.core_path;
    let hash_stmts: Vec<TokenStream> = ref_fns
        .iter()
        .map(|rf| {
            quote! {
                <Self as #core_path::pure::hash::BaseHash<__FyC>>::__fy_macro_pure_hash_idempotent(
                    __fy_v.#rf(),
                    state,
                );
            }
        })
        .collect();

    quote! {
        // SAFETY: Hashes non-`opaque` fields via `PureHash` in strict congruence with `BaseEq`,
        // matching `Hash` below identically.
        #[allow(deprecated, unreachable_code)]
        unsafe impl<'__fy_v, __FyC, #(#vis_generics),*>
            #core_path::pure::hash::BaseHash<__FyC>
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        where
            __FyC: ?::core::marker::Sized
                + #core_path::pure::ty::HasBase<Base = Self>,
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::hash::PureHash),*
        {
            #[inline]
            fn hash<__FyH: ::core::hash::Hasher>(input: &__FyC, state: &mut __FyH) {
                let __fy_v = <Self as #core_path::pure::hash::BaseHash<
                    __FyC,
                >>::__fy_macro_hash_as_base(input);
                #(#hash_stmts)*
            }
        }

        #[allow(deprecated)]
        impl<'__fy_v, #(#vis_generics),*> ::core::hash::Hash
            for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        where
            #(#vis_generics: ?::core::marker::Sized
                + #core_path::pure::view::HasView<View = #vis_generics>
                + #core_path::pure::hash::PureHash),*
        {
            #[inline]
            fn hash<__FyH: ::core::hash::Hasher>(&self, state: &mut __FyH) {
                <Self as #core_path::pure::hash::BaseHash<Self>>::hash(self, state);
            }
        }
    }
}

struct NamedPayloadNames<'a> {
    variant: &'a Ident,
    view: &'a Ident,
    module: &'a Ident,
}

fn gen_payload_view_ops(
    ctx: &EnumGenContext<'_>,
    v_ident: &Ident,
    visible_fields: &[&Ident],
    vis_generics: &[Ident],
    payload_view_ident: &Ident,
    payload_mod_ident: &Ident,
) -> Result<(TokenStream, TokenStream)> {
    let enum_ident = ctx.enum_ident;
    let child_vis = &ctx.child_vis;
    let names = NamedPayloadNames {
        variant: v_ident,
        view: payload_view_ident,
        module: payload_mod_ident,
    };

    let mut seen_ops = HashSet::new();
    let mut sub_mod_items = Vec::new();
    let mut outer_impls = Vec::new();

    for (pos, f_ident) in visible_fields.iter().enumerate() {
        let op_ident = to_upper_camel_ident(f_ident);
        if !seen_ops.insert(strip_raw_ident(&op_ident)) {
            return Err(Error::new(
                f_ident.span(),
                format!(
                    "variant `{v_ident}` field `{f_ident}` maps to duplicate projection operator name `{op_ident}`"
                ),
            ));
        }
        let (mod_item, op_impls) =
            gen_single_field_view_op(ctx, &names, f_ident, &op_ident, pos, vis_generics);
        sub_mod_items.push(mod_item);
        outer_impls.push(op_impls);
    }

    let sub_mod_doc = format!(
        "Named-field projection operator namespace for the payload view of variant `{enum_ident}::{v_ident}`."
    );
    let mod_decl = quote! {
        #[doc = #sub_mod_doc]
        #[allow(deprecated, non_camel_case_types, non_snake_case)]
        #child_vis mod #payload_mod_ident {
            #(#sub_mod_items)*
        }
    };
    Ok((mod_decl, quote!(#(#outer_impls)*)))
}

fn gen_single_field_view_op(
    ctx: &EnumGenContext<'_>,
    names: &NamedPayloadNames<'_>,
    f_ident: &Ident,
    op_ident: &Ident,
    pos: usize,
    vis_generics: &[Ident],
) -> (TokenStream, TokenStream) {
    let v_ident = names.variant;
    let payload_view_ident = names.view;
    let payload_mod_ident = names.module;
    let enum_ident = ctx.enum_ident;
    let mod_ident = &ctx.mod_ident;
    let grandchild_vis = &ctx.grandchild_vis;
    let core_path = ctx.core_path;
    let op_doc = format!(
        "Pure observation projection operator for field `{f_ident}` of the `{enum_ident}::{v_ident}` payload view (supports both by-value and by-reference forwarding)."
    );
    let target_g = &vis_generics[pos];
    let into_fn = format_ident!("__fy_into_{pos}");
    let ref_fn = format_ident!("__fy_ref_{pos}");

    let mod_item = quote! {
        #[doc = #op_doc]
        #[derive(::core::fmt::Debug)]
        #grandchild_vis struct #op_ident(());
    };

    let outer_impls = quote! {
        // SAFETY: Reduces to the root view via `HasView` and `HasBase::as_base`, then forwards to
        // `BaseFunc`.
        #[allow(deprecated)]
        unsafe impl<'__fy_b, __FyT: ?::core::marker::Sized + #core_path::pure::view::HasView>
            #core_path::pure::func::PureFunc<&'__fy_b __FyT>
            for #mod_ident::#payload_mod_ident::#op_ident
        where
            __FyT::View: #core_path::pure::ty::HasBase,
            <__FyT::View as #core_path::pure::ty::HasBase>::Base:
                #core_path::pure::func::BaseFunc<
                    #mod_ident::#payload_mod_ident::#op_ident,
                    &'__fy_b <__FyT::View as #core_path::pure::ty::HasBase>::Base,
                >,
        {
            type Output = <<__FyT::View as #core_path::pure::ty::HasBase>::Base as
                #core_path::pure::func::BaseFunc<
                    #mod_ident::#payload_mod_ident::#op_ident,
                    &'__fy_b <__FyT::View as #core_path::pure::ty::HasBase>::Base,
                >>::Output;

            #[inline]
            fn call(input: &'__fy_b __FyT) -> Self::Output {
                <Self as #core_path::pure::func::PureFunc<&'__fy_b __FyT>>::__fy_macro_forward_base_func::<
                    __FyT,
                    Self,
                >(input)
            }
        }

        // SAFETY: Extracts the target idempotent pure observation view reference by value; the
        // remaining fields are shared references with zero drop cost, so this always terminates
        // without side effects.
        #[allow(deprecated)]
        unsafe impl<
            '__fy_v,
            #(#vis_generics: ?::core::marker::Sized + #core_path::pure::view::HasView<View = #vis_generics>),*
        > #core_path::pure::func::PureFunc<#mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>>
            for #mod_ident::#payload_mod_ident::#op_ident
        {
            type Output = &'__fy_v #target_g;

            #[inline]
            fn call(
                input: #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>,
            ) -> &'__fy_v #target_g {
                <Self as #core_path::pure::func::PureFunc<
                    #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>,
                >>::__fy_macro_view(input.#into_fn())
            }
        }

        // SAFETY: Projects the target idempotent view field by reference while preserving the
        // original payload view lifetime `'__fy_v`, enabling forwarding through `&MoveView<...>`
        // and `Subset<..., MoveView<...>>`.
        #[allow(deprecated)]
        unsafe impl<
            '__fy_b,
            '__fy_v,
            #(#vis_generics: ?::core::marker::Sized + #core_path::pure::view::HasView<View = #vis_generics>),*
        > #core_path::pure::func::BaseFunc<
                #mod_ident::#payload_mod_ident::#op_ident,
                &'__fy_b #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>,
            > for #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>
        {
            type Output = &'__fy_v #target_g;

            #[inline]
            fn call(
                input: &'__fy_b #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>,
            ) -> &'__fy_v #target_g {
                <Self as #core_path::pure::func::BaseFunc<
                    #mod_ident::#payload_mod_ident::#op_ident,
                    &'__fy_b #mod_ident::#payload_view_ident<'__fy_v, #(#vis_generics),*>,
                >>::__fy_macro_view(input.#ref_fn())
            }
        }
    };

    (mod_item, outer_impls)
}
