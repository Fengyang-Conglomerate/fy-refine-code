//! Expander for `#[derive(PureEq)]`: ignores `#[refine(opaque)]` fields and generates `BaseEq`
//! together with consistent `PartialEq` + `Eq`.
//!
//! When the container is annotated with `#[refine(cross_carrier)]`, generates cross-carrier
//! generic `BaseEq<View<R>, L, R>` and symmetric `PartialEq<Self<R>>` while keeping same-type
//! `Eq`, supporting comparisons such as `Wrapper<String> == Wrapper<&str>` and cross-carrier
//! `Subset` comparisons.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Fields, Ident, Index, Path, Result, WherePredicate};

use crate::attr::{MemberAttrs, reject_packed_repr};
use crate::util::{
    CrossGenerics, GenericParamNames, SplitBounds, generics_for_view, impl_params_with_extra_types,
    merge_where_clause, replace_self_in_type_with_where, resolve_view_ident, self_type_from_input,
};

use super::{SupportedData, collect_field_types, enum_variant_ignore_pat, parse_and_validate};

/// Expands `#[derive(PureEq)]`.
pub(crate) fn expand_pure_eq(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureEq")?;
    let (attrs, data) = parse_and_validate(input, "PureEq")?;
    let core_path = attrs.core_path();
    let self_ty = self_type_from_input(input);
    let view_ident = resolve_view_ident(&input.ident, attrs.view_ident.as_ref())?;

    let (_, _, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, true)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let eq_bound = quote!(#core_path::pure::cmp::PureEq);
    let split = SplitBounds::build(&field_tys, &generic_params, &eq_bound);
    let concrete_assert = split.concrete_assertion_block(&input.generics, &self_ty, &eq_bound);
    let std_where = merge_where_clause(orig_where, split.where_predicates.clone());
    let view_generics = generics_for_view(&input.generics, &self_ty);

    let ctx = EqExpandCtx {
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
        expand_cross_carrier_eq(&ctx)
    } else {
        expand_same_type_eq(&ctx, split.where_predicates)
    }
}

struct EqExpandCtx<'a> {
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

fn expand_same_type_eq(
    ctx: &EqExpandCtx<'_>,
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
    let body_ctx = EqBodyCtx {
        ident,
        core_path,
        self_ty: ctx.self_ty,
        orig_where: ctx.orig_where,
        rbase_view: &self_view_tokens,
        l_param: &l_param,
        r_param: &r_param,
        cross: None,
    };
    let eq_body = gen_eq_body(ctx.data, &body_ctx)?;

    Ok(quote! {
        // SAFETY: Delegates non-`opaque` fields to `PureEq::pure_eq`, always terminating without
        // side effects or touching interior-mutable fields, forming strong Leibniz equivalence for
        // the type and staying strictly consistent with the `PartialEq` / `Eq` impls below.
        #[allow(deprecated, non_camel_case_types, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::cmp::BaseEq<#view_ident #ty_generics, #l_param, #r_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn eq(lhs: &#l_param, rhs: &#r_param) -> ::core::primitive::bool {
                let __fy_l: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseEq<
                    Self, #l_param, #r_param,
                >>::__fy_macro_as_base(lhs).0;
                let __fy_r: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseEq<
                    Self, #l_param, #r_param,
                >>::__fy_macro_as_rbase(rhs).0;
                <Self as #core_path::pure::cmp::BaseEq<
                    Self, #l_param, #r_param,
                >>::__fy_macro_assert_owner_view::<#ident #ty_generics>();
                #eq_body
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics ::core::cmp::PartialEq for #ident #ty_generics #std_where {
            #[inline]
            fn eq(&self, other: &Self) -> ::core::primitive::bool {
                let __fy_lv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics, #view_ident #ty_generics, #view_ident #ty_generics,
                >>::__fy_macro_view(self);
                let __fy_rv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics, #view_ident #ty_generics, #view_ident #ty_generics,
                >>::__fy_macro_view(other);
                <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics, #view_ident #ty_generics, #view_ident #ty_generics,
                >>::eq(__fy_lv, __fy_rv)
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics ::core::cmp::Eq for #ident #ty_generics #std_where {}

        const _: () = { #concrete_assert };
    })
}

fn expand_cross_carrier_eq(ctx: &EqExpandCtx<'_>) -> Result<TokenStream> {
    let ident = &ctx.input.ident;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let std_where = ctx.std_where;
    let concrete_assert = ctx.concrete_assert;
    let (impl_generics, ty_generics, _) = ctx.input.generics.split_for_impl();
    let cross = CrossGenerics::build(ctx.view_generics);
    let (_, rhs_ty_generics, _) = cross.rhs_generics.split_for_impl();
    let l_param = cross.fresh_type_ident(ctx.view_generics, "__FyL");
    let r_param = cross.fresh_type_ident(ctx.view_generics, "__FyR");
    let rbase_view = quote!(#view_ident #rhs_ty_generics);

    let mut cross_preds: Vec<WherePredicate> = Vec::new();
    for left_ty in ctx.field_tys {
        let (right_ty, changed) = cross.rename_type(left_ty);
        if changed {
            cross_preds.push(syn::parse_quote!(#left_ty: #core_path::pure::cmp::PureEq<#right_ty>));
            cross_preds.push(syn::parse_quote!(#right_ty: #core_path::pure::cmp::PureEq<#left_ty>));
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
    let peq_impl_params = cross.combined_impl_params(ctx.view_generics, &[]);
    let peq_where = cross.combined_where_clause(ctx.view_generics, cross_preds);
    let body_ctx = EqBodyCtx {
        ident,
        core_path,
        self_ty: ctx.self_ty,
        orig_where: ctx.orig_where,
        rbase_view: &rbase_view,
        l_param: &l_param,
        r_param: &r_param,
        cross: Some(&cross),
    };
    let eq_body = gen_eq_body(ctx.data, &body_ctx)?;

    Ok(quote! {
        // SAFETY: Delegates non-`opaque` fields to symmetric `PureEq<RF>::pure_eq`, always
        // terminating without side effects or touching interior-mutable fields; forms strong
        // Leibniz equivalence for identical types, preserves value-isomorphic equivalence across
        // heterogeneous carriers, and stays strictly consistent with the `PartialEq` / `Eq` impls
        // below.
        #[allow(deprecated, non_camel_case_types, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::cmp::BaseEq<#rbase_view, #l_param, #r_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn eq(lhs: &#l_param, rhs: &#r_param) -> ::core::primitive::bool {
                let __fy_l: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseEq<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_as_base(lhs).0;
                let __fy_r: &#ident #rhs_ty_generics = &<Self as #core_path::pure::cmp::BaseEq<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_as_rbase(rhs).0;
                <Self as #core_path::pure::cmp::BaseEq<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_assert_owner_view::<#ident #ty_generics>();
                <Self as #core_path::pure::cmp::BaseEq<
                    #rbase_view, #l_param, #r_param,
                >>::__fy_macro_assert_rhs_owner_view::<#ident #rhs_ty_generics>();
                #eq_body
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #peq_impl_params ::core::cmp::PartialEq<#ident #rhs_ty_generics>
            for #ident #ty_generics
        #peq_where
        {
            #[inline]
            fn eq(&self, other: &#ident #rhs_ty_generics) -> ::core::primitive::bool {
                let __fy_lv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #rbase_view, #view_ident #ty_generics, #rbase_view,
                >>::__fy_macro_view(self);
                let __fy_rv = <#rbase_view as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics, #rbase_view, #view_ident #ty_generics,
                >>::__fy_macro_view(other);
                <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #rbase_view, #view_ident #ty_generics, #rbase_view,
                >>::eq(__fy_lv, __fy_rv)
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics ::core::cmp::Eq for #ident #ty_generics #std_where {}

        const _: () = { #concrete_assert };
    })
}

struct EqBodyCtx<'a> {
    ident: &'a Ident,
    core_path: &'a Path,
    self_ty: &'a syn::Type,
    orig_where: Option<&'a syn::WhereClause>,
    rbase_view: &'a TokenStream,
    l_param: &'a Ident,
    r_param: &'a Ident,
    cross: Option<&'a CrossGenerics>,
}

impl EqBodyCtx<'_> {
    fn field_eq_expr(
        &self,
        field_ty: &syn::Type,
        lhs: &TokenStream,
        rhs: &TokenStream,
    ) -> TokenStream {
        let core_path = self.core_path;
        let rbase_view = self.rbase_view;
        let l_param = self.l_param;
        let r_param = self.r_param;
        if let Some(cross) = self.cross {
            let left_ty = replace_self_in_type_with_where(field_ty, self.self_ty, self.orig_where);
            let (right_ty, _) = cross.rename_type(&left_ty);
            quote! {
                <Self as #core_path::pure::cmp::BaseEq<#rbase_view, #l_param, #r_param>>::__fy_macro_pure_eq_cross::<
                    #left_ty,
                    #right_ty,
                >(#lhs, #rhs)
            }
        } else {
            quote! {
                <Self as #core_path::pure::cmp::BaseEq<#rbase_view, #l_param, #r_param>>::__fy_macro_pure_eq(
                    #lhs,
                    #rhs,
                )
            }
        }
    }
}

fn gen_eq_body(data: &SupportedData<'_>, ctx: &EqBodyCtx<'_>) -> Result<TokenStream> {
    match data {
        SupportedData::Struct(ds) => gen_struct_eq_body(ds, ctx),
        SupportedData::Enum(de) => gen_enum_eq_body(de, ctx),
    }
}

fn gen_struct_eq_body(ds: &syn::DataStruct, ctx: &EqBodyCtx<'_>) -> Result<TokenStream> {
    let mut checks = Vec::new();
    match &ds.fields {
        Fields::Named(named) => {
            for f in &named.named {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let f_ident = &f.ident;
                checks.push(ctx.field_eq_expr(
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
                checks.push(ctx.field_eq_expr(&f.ty, &quote!(&__fy_l.#idx), &quote!(&__fy_r.#idx)));
            }
        }
        Fields::Unit => {}
    }
    if checks.is_empty() {
        Ok(quote! {
            let _ = (__fy_l, __fy_r);
            true
        })
    } else {
        Ok(quote!(#(#checks)&&*))
    }
}

fn gen_enum_eq_body(de: &syn::DataEnum, ctx: &EqBodyCtx<'_>) -> Result<TokenStream> {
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
            arms.push(quote!((#pat, #pat) => true));
            continue;
        }
        arms.push(gen_enum_variant_eq_arm(v, ctx)?);
    }
    let fallback = if de.variants.len() > 1 {
        quote!(, _ => false)
    } else {
        TokenStream::new()
    };
    Ok(quote!(match (__fy_l, __fy_r) { #(#arms),* #fallback }))
}

fn gen_enum_variant_eq_arm(v: &syn::Variant, ctx: &EqBodyCtx<'_>) -> Result<TokenStream> {
    let enum_ident = ctx.ident;
    let v_ident = &v.ident;
    match &v.fields {
        Fields::Unit => Ok(quote!((#enum_ident::#v_ident, #enum_ident::#v_ident) => true)),
        Fields::Unnamed(unnamed) => {
            let mut l_pats = Vec::new();
            let mut r_pats = Vec::new();
            let mut checks = Vec::new();
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    l_pats.push(quote!(_));
                    r_pats.push(quote!(_));
                } else {
                    let lb = format_ident!("__fy_l{i}");
                    let rb = format_ident!("__fy_r{i}");
                    l_pats.push(quote!(#lb));
                    r_pats.push(quote!(#rb));
                    checks.push(ctx.field_eq_expr(&f.ty, &quote!(#lb), &quote!(#rb)));
                }
            }
            let expr = if checks.is_empty() {
                quote!(true)
            } else {
                quote!(#(#checks)&&*)
            };
            Ok(quote! {
                (#enum_ident::#v_ident(#(#l_pats),*), #enum_ident::#v_ident(#(#r_pats),*)) => #expr
            })
        }
        Fields::Named(named) => {
            let mut l_pats = Vec::new();
            let mut r_pats = Vec::new();
            let mut checks = Vec::new();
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
                checks.push(ctx.field_eq_expr(&f.ty, &quote!(#lb), &quote!(#rb)));
            }
            let dots = if has_skipped {
                quote!(..)
            } else {
                TokenStream::new()
            };
            let expr = if checks.is_empty() {
                quote!(true)
            } else {
                quote!(#(#checks)&&*)
            };
            let comma = if !l_pats.is_empty() && has_skipped {
                quote!(,)
            } else {
                TokenStream::new()
            };
            Ok(quote! {
                (#enum_ident::#v_ident { #(#l_pats),* #comma #dots }, #enum_ident::#v_ident { #(#r_pats),* #comma #dots }) => #expr
            })
        }
    }
}
