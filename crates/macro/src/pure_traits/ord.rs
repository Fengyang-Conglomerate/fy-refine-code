//! Expander for `#[derive(PureOrd)]`: ignores `#[refine(opaque)]` fields and generates `BaseOrd`
//! together with consistent `PartialOrd` + `Ord`.
//!
//! Enums are compared by variant **declaration order** (not explicit discriminant values), matching
//! the generated `Ord` implementation strictly; when the container is annotated with
//! `#[refine(cross_carrier)]`, generates cross-carrier generic `BaseOrd<View<R>, L, R>` and
//! symmetric `PartialOrd<Self<R>>` while keeping same-type `Ord`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Fields, Ident, Index, Path, Result, WherePredicate};

use crate::attr::{MemberAttrs, reject_packed_repr};
use crate::util::{
    CrossGenerics, GenericParamNames, SplitBounds, generics_for_view, impl_params_with_extra_types,
    merge_where_clause, replace_self_in_type_with_where, resolve_view_ident, self_type_from_input,
};

use super::{SupportedData, collect_field_types, enum_variant_ignore_pat, parse_and_validate};

/// Expands `#[derive(PureOrd)]`.
pub(crate) fn expand_pure_ord(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureOrd")?;
    let (attrs, data) = parse_and_validate(input, "PureOrd")?;
    let core_path = attrs.core_path();
    let self_ty = self_type_from_input(input);
    let view_ident = resolve_view_ident(&input.ident, attrs.view_ident.as_ref())?;

    let (_, _, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, true)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let ord_bound = quote!(#core_path::pure::cmp::PureOrd);
    let split = SplitBounds::build(&field_tys, &generic_params, &ord_bound);
    let concrete_assert = split.concrete_assertion_block(&input.generics, &self_ty, &ord_bound);
    let std_where = merge_where_clause(orig_where, split.where_predicates.clone());
    let view_generics = generics_for_view(&input.generics, &self_ty);

    let ctx = OrdExpandCtx {
        input,
        data: &data,
        core_path: &core_path,
        self_ty: &self_ty,
        orig_where,
        view_ident: &view_ident,
        field_tys: &field_tys,
        generic_params: &generic_params,
        view_generics: &view_generics,
        std_where: std_where.as_ref(),
        concrete_assert: &concrete_assert,
    };

    if attrs.cross_carrier {
        expand_cross_carrier_ord(&ctx)
    } else {
        expand_same_type_ord(&ctx, split.where_predicates)
    }
}

struct OrdExpandCtx<'a> {
    input: &'a DeriveInput,
    data: &'a SupportedData<'a>,
    core_path: &'a Path,
    self_ty: &'a syn::Type,
    orig_where: Option<&'a syn::WhereClause>,
    view_ident: &'a Ident,
    field_tys: &'a [syn::Type],
    generic_params: &'a GenericParamNames,
    view_generics: &'a syn::Generics,
    std_where: Option<&'a syn::WhereClause>,
    concrete_assert: &'a TokenStream,
}

fn emit_same_type_ord_impl(ctx: &OrdExpandCtx<'_>) -> TokenStream {
    let ident = &ctx.input.ident;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let std_where = ctx.std_where;
    let (impl_generics, ty_generics, _) = ctx.input.generics.split_for_impl();
    quote! {
        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics ::core::cmp::Ord for #ident #ty_generics #std_where {
            #[inline]
            fn cmp(&self, other: &Self) -> ::core::cmp::Ordering {
                let __fy_lv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics, #view_ident #ty_generics, #view_ident #ty_generics,
                >>::__fy_macro_ord_view(self);
                let __fy_rv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics, #view_ident #ty_generics, #view_ident #ty_generics,
                >>::__fy_macro_ord_view(other);
                <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics, #view_ident #ty_generics, #view_ident #ty_generics,
                >>::cmp(__fy_lv, __fy_rv)
            }
        }
    }
}

fn expand_same_type_ord(
    ctx: &OrdExpandCtx<'_>,
    field_preds: Vec<WherePredicate>,
) -> Result<TokenStream> {
    let ident = &ctx.input.ident;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let std_where = ctx.std_where;
    let concrete_assert = ctx.concrete_assert;
    let (impl_generics, ty_generics, _) = ctx.input.generics.split_for_impl();
    let l_param = ctx.generic_params.fresh_type_ident("__FyL");
    let r_param = ctx.generic_params.fresh_type_ident("__FyR");
    let self_view_tokens = quote!(Self);

    let base_impl_params =
        impl_params_with_extra_types(ctx.view_generics, &[quote!(#l_param), quote!(#r_param)]);
    let mut base_extra = vec![
        syn::parse_quote!(#l_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #view_ident #ty_generics>),
        syn::parse_quote!(#r_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #view_ident #ty_generics>),
    ];
    base_extra.extend(field_preds);
    let base_where = merge_where_clause(ctx.view_generics.where_clause.as_ref(), base_extra);
    let body_ctx = OrdBodyCtx {
        ident,
        core_path,
        self_ty: ctx.self_ty,
        orig_where: ctx.orig_where,
        rbase_view: &self_view_tokens,
        l_param: &l_param,
        r_param: &r_param,
        cross: None,
    };
    let ord_body = gen_ord_body(ctx.data, &body_ctx)?;
    let ord_impl = emit_same_type_ord_impl(ctx);

    Ok(quote! {
        // SAFETY: Lexicographically delegates non-`opaque` fields to `PureOrd::pure_cmp` and
        // orders enum variants by declaration order, always terminating without side effects and
        // staying strictly consistent with `BaseEq` and the `PartialOrd` / `Ord` impls below.
        #[allow(deprecated, non_camel_case_types, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::cmp::BaseOrd<#view_ident #ty_generics, #l_param, #r_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn cmp(lhs: &#l_param, rhs: &#r_param) -> ::core::cmp::Ordering {
                let __fy_l: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseOrd<
                    Self, #l_param, #r_param,
                >>::__fy_macro_ord_as_base(lhs).0;
                let __fy_r: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseOrd<
                    Self, #l_param, #r_param,
                >>::__fy_macro_ord_as_rbase(rhs).0;
                <Self as #core_path::pure::cmp::BaseOrd<
                    Self, #l_param, #r_param,
                >>::__fy_macro_ord_assert_owner_view::<#ident #ty_generics>();
                #ord_body
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics ::core::cmp::PartialOrd for #ident #ty_generics #std_where {
            #[inline]
            fn partial_cmp(&self, other: &Self) -> ::core::option::Option<::core::cmp::Ordering> {
                ::core::option::Option::Some(::core::cmp::Ord::cmp(self, other))
            }
        }

        #ord_impl

        const _: () = { #concrete_assert };
    })
}

fn expand_cross_carrier_ord(ctx: &OrdExpandCtx<'_>) -> Result<TokenStream> {
    let ident = &ctx.input.ident;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let concrete_assert = ctx.concrete_assert;
    let (_, ty_generics, _) = ctx.input.generics.split_for_impl();
    let cross = CrossGenerics::build(ctx.view_generics);
    let (_, rhs_ty_generics, _) = cross.rhs_generics.split_for_impl();
    let l_param = cross.fresh_type_ident(ctx.view_generics, "__FyL");
    let r_param = cross.fresh_type_ident(ctx.view_generics, "__FyR");
    let rbase_view = quote!(#view_ident #rhs_ty_generics);

    let mut cross_preds: Vec<WherePredicate> = Vec::new();
    for left_ty in ctx.field_tys {
        let (right_ty, changed) = cross.rename_type(left_ty);
        if changed {
            cross_preds
                .push(syn::parse_quote!(#left_ty: #core_path::pure::cmp::PureOrd<#right_ty>));
            cross_preds
                .push(syn::parse_quote!(#right_ty: #core_path::pure::cmp::PureOrd<#left_ty>));
        }
    }

    let base_impl_params =
        cross.combined_impl_params(ctx.view_generics, &[quote!(#l_param), quote!(#r_param)]);
    let mut base_extra = vec![
        syn::parse_quote!(#l_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #view_ident #ty_generics>),
        syn::parse_quote!(#r_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #rbase_view>),
    ];
    base_extra.extend(cross_preds.clone());
    let base_where = cross.combined_where_clause(ctx.view_generics, base_extra);
    let pord_impl_params = cross.combined_impl_params(ctx.view_generics, &[]);
    let pord_where = cross.combined_where_clause(ctx.view_generics, cross_preds);
    let body_ctx = OrdBodyCtx {
        ident,
        core_path,
        self_ty: ctx.self_ty,
        orig_where: ctx.orig_where,
        rbase_view: &rbase_view,
        l_param: &l_param,
        r_param: &r_param,
        cross: Some(&cross),
    };
    let ord_body = gen_ord_body(ctx.data, &body_ctx)?;
    let ord_impl = emit_same_type_ord_impl(ctx);

    Ok(quote! {
        // SAFETY: Lexicographically delegates non-`opaque` fields to symmetric
        // `PureOrd<RF>::pure_cmp` and orders enum variants by declaration order, always
        // terminating without side effects and staying strictly consistent with cross-carrier
        // `BaseEq` and the `PartialOrd` / `Ord` impls below.
        #[allow(deprecated, non_camel_case_types, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::cmp::BaseOrd<#rbase_view, #l_param, #r_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn cmp(lhs: &#l_param, rhs: &#r_param) -> ::core::cmp::Ordering {
                let __fy_l: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseOrd<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_ord_as_base(lhs).0;
                let __fy_r: &#ident #rhs_ty_generics = &<Self as #core_path::pure::cmp::BaseOrd<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_ord_as_rbase(rhs).0;
                <Self as #core_path::pure::cmp::BaseOrd<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_ord_assert_owner_view::<#ident #ty_generics>();
                <Self as #core_path::pure::cmp::BaseOrd<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_ord_assert_rhs_owner_view::<#ident #rhs_ty_generics>();
                #ord_body
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #pord_impl_params ::core::cmp::PartialOrd<#ident #rhs_ty_generics>
            for #ident #ty_generics
        #pord_where
        {
            #[inline]
            fn partial_cmp(
                &self,
                other: &#ident #rhs_ty_generics,
            ) -> ::core::option::Option<::core::cmp::Ordering> {
                let __fy_lv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #rbase_view, #view_ident #ty_generics, #rbase_view,
                >>::__fy_macro_ord_view(self);
                let __fy_rv = <#rbase_view as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics, #rbase_view, #view_ident #ty_generics,
                >>::__fy_macro_ord_view(other);
                ::core::option::Option::Some(
                    <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                        #rbase_view, #view_ident #ty_generics, #rbase_view,
                    >>::cmp(__fy_lv, __fy_rv),
                )
            }
        }

        #ord_impl

        const _: () = { #concrete_assert };
    })
}

struct OrdBodyCtx<'a> {
    ident: &'a Ident,
    core_path: &'a Path,
    self_ty: &'a syn::Type,
    orig_where: Option<&'a syn::WhereClause>,
    rbase_view: &'a TokenStream,
    l_param: &'a Ident,
    r_param: &'a Ident,
    cross: Option<&'a CrossGenerics>,
}

impl OrdBodyCtx<'_> {
    fn field_cmp_stmt(
        &self,
        field_ty: &syn::Type,
        lhs: &TokenStream,
        rhs: &TokenStream,
    ) -> TokenStream {
        let core_path = self.core_path;
        let rbase_view = self.rbase_view;
        let l_param = self.l_param;
        let r_param = self.r_param;
        let call_expr = if let Some(cross) = self.cross {
            let left_ty = replace_self_in_type_with_where(field_ty, self.self_ty, self.orig_where);
            let (right_ty, _) = cross.rename_type(&left_ty);
            quote! {
                <Self as #core_path::pure::cmp::BaseOrd<#rbase_view, #l_param, #r_param>>::__fy_macro_pure_cmp_cross::<
                    #left_ty,
                    #right_ty,
                >(#lhs, #rhs)
            }
        } else {
            quote! {
                <Self as #core_path::pure::cmp::BaseOrd<#rbase_view, #l_param, #r_param>>::__fy_macro_pure_cmp(
                    #lhs,
                    #rhs,
                )
            }
        };
        quote! {
            match #call_expr {
                ::core::cmp::Ordering::Equal => {}
                __fy_ord => return __fy_ord,
            }
        }
    }
}

fn gen_ord_body(data: &SupportedData<'_>, ctx: &OrdBodyCtx<'_>) -> Result<TokenStream> {
    match data {
        SupportedData::Struct(ds) => gen_struct_ord_body(ds, ctx),
        SupportedData::Enum(de) => gen_enum_ord_body(de, ctx),
    }
}

fn gen_struct_ord_body(ds: &syn::DataStruct, ctx: &OrdBodyCtx<'_>) -> Result<TokenStream> {
    let mut stmts = Vec::new();
    match &ds.fields {
        Fields::Named(named) => {
            for f in &named.named {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let f_ident = &f.ident;
                stmts.push(ctx.field_cmp_stmt(
                    &f.ty,
                    &quote!(&__fy_l.#f_ident),
                    &quote!(&__fy_r.#f_ident),
                ));
            }
        }
        Fields::Unnamed(unnamed) => {
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let idx = Index::from(i);
                stmts.push(ctx.field_cmp_stmt(&f.ty, &quote!(&__fy_l.#idx), &quote!(&__fy_r.#idx)));
            }
        }
        Fields::Unit => {}
    }
    if stmts.is_empty() {
        Ok(quote! {
            let _ = (__fy_l, __fy_r);
            ::core::cmp::Ordering::Equal
        })
    } else {
        Ok(quote! {
            #(#stmts)*
            ::core::cmp::Ordering::Equal
        })
    }
}

fn gen_enum_ord_body(de: &syn::DataEnum, ctx: &OrdBodyCtx<'_>) -> Result<TokenStream> {
    if de.variants.is_empty() {
        return Ok(quote! {
            let _ = __fy_r;
            match *__fy_l {}
        });
    }
    let mut arms = Vec::with_capacity(de.variants.len());
    for v in &de.variants {
        if MemberAttrs::parse(&v.attrs)?.opaque {
            let pat = enum_variant_ignore_pat(ctx.ident, v);
            arms.push(quote!((#pat, #pat) => ::core::cmp::Ordering::Equal));
            continue;
        }
        arms.push(gen_enum_variant_ord_arm(v, ctx)?);
    }
    if de.variants.len() == 1 {
        Ok(quote!(match (__fy_l, __fy_r) { #(#arms),* }))
    } else {
        let disc_arms: Vec<TokenStream> = de
            .variants
            .iter()
            .enumerate()
            .map(|(idx, v)| {
                let pat = enum_variant_ignore_pat(ctx.ident, v);
                quote!(#pat => #idx)
            })
            .collect();
        Ok(quote! {
            match (__fy_l, __fy_r) {
                #(#arms,)*
                (__fy_a, __fy_b) => {
                    let __fy_ai: ::core::primitive::usize = match __fy_a { #(#disc_arms),* };
                    let __fy_bi: ::core::primitive::usize = match __fy_b { #(#disc_arms),* };
                    ::core::cmp::Ord::cmp(&__fy_ai, &__fy_bi)
                }
            }
        })
    }
}

fn gen_enum_variant_ord_arm(v: &syn::Variant, ctx: &OrdBodyCtx<'_>) -> Result<TokenStream> {
    let enum_ident = ctx.ident;
    let v_ident = &v.ident;
    match &v.fields {
        Fields::Unit => Ok(
            quote!((#enum_ident::#v_ident, #enum_ident::#v_ident) => ::core::cmp::Ordering::Equal),
        ),
        Fields::Unnamed(unnamed) => {
            let mut l_pats = Vec::new();
            let mut r_pats = Vec::new();
            let mut stmts = Vec::new();
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    l_pats.push(quote!(_));
                    r_pats.push(quote!(_));
                } else {
                    let lb = format_ident!("__fy_l{i}");
                    let rb = format_ident!("__fy_r{i}");
                    l_pats.push(quote!(#lb));
                    r_pats.push(quote!(#rb));
                    stmts.push(ctx.field_cmp_stmt(&f.ty, &quote!(#lb), &quote!(#rb)));
                }
            }
            Ok(quote! {
                (#enum_ident::#v_ident(#(#l_pats),*), #enum_ident::#v_ident(#(#r_pats),*)) => {
                    #(#stmts)*
                    ::core::cmp::Ordering::Equal
                }
            })
        }
        Fields::Named(named) => {
            let mut l_pats = Vec::new();
            let mut r_pats = Vec::new();
            let mut stmts = Vec::new();
            let mut has_skipped = false;
            for (i, f) in named.named.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    has_skipped = true;
                    continue;
                }
                let f_ident = &f.ident;
                let lb = format_ident!("__fy_l{i}");
                let rb = format_ident!("__fy_r{i}");
                l_pats.push(quote!(#f_ident: #lb));
                r_pats.push(quote!(#f_ident: #rb));
                stmts.push(ctx.field_cmp_stmt(&f.ty, &quote!(#lb), &quote!(#rb)));
            }
            let dots = if has_skipped {
                quote!(..)
            } else {
                TokenStream::new()
            };
            let comma = if !l_pats.is_empty() && has_skipped {
                quote!(,)
            } else {
                TokenStream::new()
            };
            Ok(quote! {
                (#enum_ident::#v_ident { #(#l_pats),* #comma #dots }, #enum_ident::#v_ident { #(#r_pats),* #comma #dots }) => {
                    #(#stmts)*
                    ::core::cmp::Ordering::Equal
                }
            })
        }
    }
}
