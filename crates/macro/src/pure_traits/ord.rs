//! Expander for `#[derive(PureOrd)]`: ignores `#[refine(opaque)]` fields and generates `BaseOrd`
//! together with consistent `PartialOrd` + `Ord`.
//!
//! Enums are compared by variant **declaration order** (not explicit discriminant values), matching
//! the generated `Ord` implementation strictly.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Fields, Ident, Index, Path, Result};

use crate::attr::{MemberAttrs, reject_packed_repr};
use crate::util::{
    GenericParamNames, SplitBounds, generics_for_view, impl_params_with_extra_types,
    merge_where_clause, resolve_view_ident, self_type_from_input,
};

use super::{SupportedData, collect_field_types, enum_variant_ignore_pat, parse_and_validate};

/// Expands `#[derive(PureOrd)]`.
pub(crate) fn expand_pure_ord(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureOrd")?;
    let (attrs, data) = parse_and_validate(input, "PureOrd")?;
    let core_path = attrs.core_path();
    let ident = &input.ident;
    let self_ty = self_type_from_input(input);
    let view_ident = resolve_view_ident(ident, attrs.view_ident.as_ref())?;

    let (impl_generics, ty_generics, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, true)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let ord_bound = quote!(#core_path::pure::cmp::PureOrd);
    let split = SplitBounds::build(&field_tys, &generic_params, &ord_bound);
    let concrete_assert = split.concrete_assertion_block(&input.generics, &self_ty, &ord_bound);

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
    let ord_body = gen_ord_body(ident, &data, &core_path, &l_param, &r_param)?;

    Ok(quote! {
        // SAFETY: Lexicographically delegates non-`opaque` fields to `PureOrd::pure_cmp` and
        // orders enum variants by declaration order, always terminating without side effects and
        // staying strictly consistent with `BaseEq` and the `PartialOrd` / `Ord` impls below.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::cmp::BaseOrd<#view_ident #ty_generics, #l_param, #r_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn cmp(lhs: &#l_param, rhs: &#r_param) -> ::core::cmp::Ordering {
                let __fy_l: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseOrd<
                    Self,
                    #l_param,
                    #r_param,
                >>::__fy_macro_ord_as_base(lhs)
                    .0;
                let __fy_r: &#ident #ty_generics = &<Self as #core_path::pure::cmp::BaseOrd<
                    Self,
                    #l_param,
                    #r_param,
                >>::__fy_macro_ord_as_rbase(rhs)
                    .0;
                <Self as #core_path::pure::cmp::BaseOrd<
                    Self,
                    #l_param,
                    #r_param,
                >>::__fy_macro_ord_assert_owner_view::<#ident #ty_generics>();
                #ord_body
            }
        }

        #[allow(deprecated)]
        impl #impl_generics ::core::cmp::PartialOrd for #ident #ty_generics #std_where {
            #[inline]
            fn partial_cmp(&self, other: &Self) -> ::core::option::Option<::core::cmp::Ordering> {
                ::core::option::Option::Some(::core::cmp::Ord::cmp(self, other))
            }
        }

        #[allow(deprecated)]
        impl #impl_generics ::core::cmp::Ord for #ident #ty_generics #std_where {
            #[inline]
            fn cmp(&self, other: &Self) -> ::core::cmp::Ordering {
                let __fy_lv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                >>::__fy_macro_ord_view(self);
                let __fy_rv = <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                >>::__fy_macro_ord_view(other);
                <#view_ident #ty_generics as #core_path::pure::cmp::BaseOrd<
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                    #view_ident #ty_generics,
                >>::cmp(__fy_lv, __fy_rv)
            }
        }

        const _: () = {
            #concrete_assert
        };
    })
}

fn gen_ord_body(
    ident: &Ident,
    data: &SupportedData<'_>,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
    match data {
        SupportedData::Struct(ds) => gen_struct_ord_body(ds, core_path, l_param, r_param),
        SupportedData::Enum(de) => gen_enum_ord_body(ident, de, core_path, l_param, r_param),
    }
}

fn gen_struct_ord_body(
    ds: &syn::DataStruct,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
    let mut stmts = Vec::new();
    match &ds.fields {
        Fields::Named(named) => {
            for f in &named.named {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let f_ident = &f.ident;
                stmts.push(quote! {
                    match <Self as #core_path::pure::cmp::BaseOrd<Self, #l_param, #r_param>>::__fy_macro_pure_cmp(
                        &__fy_l.#f_ident,
                        &__fy_r.#f_ident,
                    ) {
                        ::core::cmp::Ordering::Equal => {}
                        __fy_ord => return __fy_ord,
                    }
                });
            }
        }
        Fields::Unnamed(unnamed) => {
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let idx = Index::from(i);
                stmts.push(quote! {
                    match <Self as #core_path::pure::cmp::BaseOrd<Self, #l_param, #r_param>>::__fy_macro_pure_cmp(
                        &__fy_l.#idx,
                        &__fy_r.#idx,
                    ) {
                        ::core::cmp::Ordering::Equal => {}
                        __fy_ord => return __fy_ord,
                    }
                });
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

fn gen_enum_ord_body(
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
            arms.push(quote!((#pat, #pat) => ::core::cmp::Ordering::Equal));
            continue;
        }
        arms.push(gen_enum_variant_ord_arm(
            ident, v, core_path, l_param, r_param,
        )?);
    }
    if de.variants.len() == 1 {
        Ok(quote!(match (__fy_l, __fy_r) { #(#arms),* }))
    } else {
        let disc_arms: Vec<TokenStream> = de
            .variants
            .iter()
            .enumerate()
            .map(|(idx, v)| {
                let pat = enum_variant_ignore_pat(ident, v);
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

fn gen_enum_variant_ord_arm(
    enum_ident: &Ident,
    v: &syn::Variant,
    core_path: &Path,
    l_param: &Ident,
    r_param: &Ident,
) -> Result<TokenStream> {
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
                    stmts.push(quote! {
                        match <Self as #core_path::pure::cmp::BaseOrd<Self, #l_param, #r_param>>::__fy_macro_pure_cmp(
                            #lb,
                            #rb,
                        ) {
                            ::core::cmp::Ordering::Equal => {}
                            __fy_ord => return __fy_ord,
                        }
                    });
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
                stmts.push(quote! {
                    match <Self as #core_path::pure::cmp::BaseOrd<Self, #l_param, #r_param>>::__fy_macro_pure_cmp(
                        #lb,
                        #rb,
                    ) {
                        ::core::cmp::Ordering::Equal => {}
                        __fy_ord => return __fy_ord,
                    }
                });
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
