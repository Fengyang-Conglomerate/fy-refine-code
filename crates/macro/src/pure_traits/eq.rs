//! Expander for `#[derive(PureEq)]`: ignores `#[refine(opaque)]` fields and generates `BaseEq`
//! together with consistent `PartialEq` + `Eq`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Fields, Ident, Index, Path, Result};

use crate::attr::{MemberAttrs, reject_packed_repr};
use crate::util::{
    GenericParamNames, SplitBounds, generics_for_view, impl_params_with_extra_types,
    merge_where_clause, resolve_view_ident, self_type_from_input,
};

use super::{SupportedData, collect_field_types, enum_variant_ignore_pat, parse_and_validate};

/// Expands `#[derive(PureEq)]`.
pub(crate) fn expand_pure_eq(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureEq")?;
    let (attrs, data) = parse_and_validate(input, "PureEq")?;
    let core_path = attrs.core_path();
    let ident = &input.ident;
    let self_ty = self_type_from_input(input);
    let view_ident = resolve_view_ident(ident, attrs.view_ident.as_ref())?;

    let (impl_generics, ty_generics, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, true)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let eq_bound = quote!(#core_path::pure::cmp::PureEq);
    let split = SplitBounds::build(&field_tys, &generic_params, &eq_bound);
    let concrete_assert = split.concrete_assertion_block(&input.generics, &self_ty, &eq_bound);

    let std_where = merge_where_clause(orig_where, split.where_predicates.clone());
    let view_generics = generics_for_view(&input.generics, &self_ty);
    let l_param = generic_params.fresh_type_ident("__FyL");
    let r_param = generic_params.fresh_type_ident("__FyR");

    let base_impl_params =
        impl_params_with_extra_types(&view_generics, &[quote!(#l_param), quote!(#r_param)]);
    let mut base_extra = vec![
        syn::parse_quote!(#l_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #view_ident #ty_generics>),
        syn::parse_quote!(#r_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #view_ident #ty_generics>),
    ];
    base_extra.extend(split.where_predicates);
    let base_where = merge_where_clause(view_generics.where_clause.as_ref(), base_extra);
    let eq_body = gen_eq_body(ident, &data, &core_path, &l_param, &r_param)?;

    Ok(quote! {
        // SAFETY: Delegates non-`opaque` fields to `PureEq::pure_eq`, always terminating without
        // side effects or touching interior-mutable fields, forming strong Leibniz equivalence for
        // the type and staying strictly consistent with the `PartialEq` / `Eq` impls below.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::cmp::BaseEq<#view_ident #ty_generics, #l_param, #r_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn eq(lhs: &#l_param, rhs: &#r_param) -> ::core::primitive::bool {
                let __fy_l: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseEq<
                    Self,
                    #l_param,
                    #r_param,
                >>::__fy_macro_as_base(lhs)
                    .0;
                let __fy_r: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseEq<
                    Self,
                    #l_param,
                    #r_param,
                >>::__fy_macro_as_rbase(rhs)
                    .0;
                <Self as #core_path::pure::cmp::BaseEq<
                    Self,
                    #l_param,
                    #r_param,
                >>::__fy_macro_assert_owner_view::<#ident #ty_generics>();
                #eq_body
            }
        }

        #[allow(deprecated)]
        impl #impl_generics ::core::cmp::PartialEq for #ident #ty_generics #std_where {
            #[inline]
            fn eq(&self, other: &Self) -> ::core::primitive::bool {
                let __fy_lv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                >>::__fy_macro_view(self);
                let __fy_rv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                >>::__fy_macro_view(other);
                <#view_ident #ty_generics as #core_path::pure::cmp::BaseEq<
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                >>::eq(__fy_lv, __fy_rv)
            }
        }

        #[allow(deprecated)]
        impl #impl_generics ::core::cmp::Eq for #ident #ty_generics #std_where {}

        const _: () = {
            #concrete_assert
        };
    })
}

fn gen_eq_body(
    ident: &Ident,
    data: &SupportedData<'_>,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
    match data {
        SupportedData::Struct(ds) => gen_struct_eq_body(ds, core_path, l_param, r_param),
        SupportedData::Enum(de) => gen_enum_eq_body(ident, de, core_path, l_param, r_param),
    }
}

fn gen_struct_eq_body(
    ds: &syn::DataStruct,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
    let mut checks = Vec::new();
    match &ds.fields {
        Fields::Named(named) => {
            for f in &named.named {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let f_ident = &f.ident;
                checks.push(quote! {
                    <Self as #core_path::pure::cmp::BaseEq<Self, #l_param, #r_param>>::__fy_macro_pure_eq(
                        &__fy_l.#f_ident,
                        &__fy_r.#f_ident,
                    )
                });
            }
        }
        Fields::Unnamed(unnamed) => {
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let idx = Index::from(i);
                checks.push(quote! {
                    <Self as #core_path::pure::cmp::BaseEq<Self, #l_param, #r_param>>::__fy_macro_pure_eq(
                        &__fy_l.#idx,
                        &__fy_r.#idx,
                    )
                });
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

fn gen_enum_eq_body(
    ident: &Ident,
    de: &syn::DataEnum,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
    if de.variants.is_empty() {
        return Ok(quote! {
            let _ = __fy_r;
            match *__fy_l {}
        });
    }
    let mut arms = Vec::with_capacity(de.variants.len());
    for v in &de.variants {
        if MemberAttrs::parse(&v.attrs)?.opaque {
            let pat = enum_variant_ignore_pat(ident, v);
            arms.push(quote!((#pat, #pat) => true));
            continue;
        }
        arms.push(gen_enum_variant_eq_arm(
            ident, v, core_path, l_param, r_param,
        )?);
    }
    let fallback = if de.variants.len() > 1 {
        quote!(, _ => false)
    } else {
        TokenStream::new()
    };
    Ok(quote!(match (__fy_l, __fy_r) { #(#arms),* #fallback }))
}

fn gen_enum_variant_eq_arm(
    enum_ident: &Ident,
    v: &syn::Variant,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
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
                    checks.push(quote!(
                        <Self as #core_path::pure::cmp::BaseEq<Self, #l_param, #r_param>>::__fy_macro_pure_eq(
                            #lb,
                            #rb,
                        )
                    ));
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
                checks.push(quote!(
                    <Self as #core_path::pure::cmp::BaseEq<Self, #l_param, #r_param>>::__fy_macro_pure_eq(
                        #lb,
                        #rb,
                    )
                ));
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
