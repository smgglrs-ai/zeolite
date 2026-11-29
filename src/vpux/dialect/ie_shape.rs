//! The shape-to-4D alignment machinery, 1:1 from
//! `dialect/IE/transforms/passes/convert_shape_to_4d.cpp:53-572` (the pure
//! shape-algebra helpers ConvertShapeTo4DPass and the softmax converters
//! share). Each function cites its C++ lines; the unit tests port the
//! worked examples from the reference comments (which are lit-test
//! expectations upstream).

/// convert_shape_to_4d.cpp:53
pub const TARGET_TENSOR_DIM: usize = 4;

/// convert_shape_to_4d.cpp:55 — MergeMapItem / MergeMap.
pub type MergeMapItem = Vec<i64>;
pub type MergeMap = Vec<MergeMapItem>;

/// convert_shape_to_4d.cpp:58-61 `isTrivialDim` — dynamic dims (negative)
/// are marked by mlir::ShapedType::kDynamic and are NOT trivial.
pub fn is_trivial_dim(dim: i64) -> bool {
    dim == 1
}

/// convert_shape_to_4d.cpp:63-81 `alignShapeToReferenceShapeSize` — pad a
/// shape up to `ref_size` dims. `extend_on_h` inserts at position 2 (the
/// H dim of NCHW) and may only add 1 or 2 dims; the default pads leading
/// 1s.
pub fn align_shape_to_reference_shape_size(
    ref_size: usize,
    shape: &mut Vec<i64>,
    extend_on_h: bool,
) -> Result<(), String> {
    if ref_size < shape.len() {
        // VPUX_THROW_UNLESS(refSize >= shape.size(), ...)
        return Err(format!(
            "The reference shape size({ref_size}) < shape size({})",
            shape.len()
        ));
    }
    let diff = ref_size - shape.len();
    if diff != 0 {
        if extend_on_h {
            if !(diff < 3 && diff >= 1) {
                return Err(format!(
                    "Extend on H does not support reference shape size({ref_size}) and shape size({})",
                    shape.len()
                ));
            }
            if diff == 2 {
                shape.push(1);
            }
            shape.insert(2, 1);
        } else {
            let mut pad = vec![1i64; diff];
            pad.append(shape);
            *shape = pad;
        }
    }
    Ok(())
}

/// convert_shape_to_4d.cpp:83-96 `alignShapes` — rank-align the two
/// operands of an eltwise op (auto_broadcast semantics: plain leading-1
/// padding; the non-broadcast PRelu-style channel mapping keyed on
/// smallShape[0] == largeShape[1]).
pub fn align_shapes(
    small_shape: &mut Vec<i64>,
    large_shape: &[i64],
    auto_broadcast: bool,
) -> Result<(), String> {
    if auto_broadcast {
        align_shape_to_reference_shape_size(large_shape.len(), small_shape, false)
    } else if small_shape.len() == 1 && small_shape[0] == large_shape[1] {
        // Some operations need to map their channels first. e.g. PRelu
        small_shape.insert(0, 1);
        let mut pad = vec![1i64; large_shape.len() - 2];
        pad.append(small_shape);
        *small_shape = pad;
        Ok(())
    } else {
        align_shape_to_reference_shape_size(large_shape.len(), small_shape, false)
    }
}

/// convert_shape_to_4d.cpp:98-114 `getBalancedDimIndex` — split point that
/// keeps the front/back partial products as close as possible.
pub fn get_balanced_dim_index(shape: &[i64]) -> usize {
    let mut dim_h: i64 = 1;
    let mut dim_w: i64 = 1;
    let mut front: usize = 0;
    let mut back: usize = shape.len();

    while front < back {
        if dim_w < dim_h {
            back -= 1;
            dim_w *= shape[back];
        } else {
            dim_h *= shape[front];
            front += 1;
        }
    }
    front
}

/// convert_shape_to_4d.cpp:116-127 `alignShapeWithDimMap` — one output dim
/// per merge-map group (the product of the group's dims).
/// (`makeShape(originShape, 0, 1)` = an EMPTY shape — dynamic_attrs.hpp:306
/// "initialized with the given value expanded to the given size" with
/// size 0 — then one push_back per group.)
pub fn align_shape_with_dim_map(origin_shape: &[i64], mapper: &MergeMap) -> Vec<i64> {
    let mut ret_new_shape: Vec<i64> = Vec::new();
    for dims in mapper {
        let mut dim_size: i64 = 1;
        for &i in dims {
            dim_size *= origin_shape[i as usize];
        }
        ret_new_shape.push(dim_size);
    }
    ret_new_shape
}

/// convert_shape_to_4d.cpp:129-134 `alignShapeTo4D`.
pub fn align_shape_to_4d(origin_shape: &[i64], mapper: &MergeMap, extend_on_h: bool) -> Vec<i64> {
    let mut new_shape = if extend_on_h {
        origin_shape.to_vec()
    } else {
        align_shape_with_dim_map(origin_shape, mapper)
    };
    // alignShapeToReferenceShapeSize(TARGET_TENSOR_DIM, ...) — the pad
    // cannot fail here: extendOnH is only taken with rank < 4 and the map
    // path produces rank <= the original rank (<= 4 on the corpus paths).
    align_shape_to_reference_shape_size(TARGET_TENSOR_DIM, &mut new_shape, extend_on_h)
        .expect("alignShapeTo4D pad");
    new_shape
}

/// convert_shape_to_4d.cpp:136-142 `getTrivialMap` — one group per dim.
pub fn get_trivial_map(size: usize) -> MergeMap {
    (0..size as i64).map(|counter| vec![counter]).collect()
}

fn irange(from: i64, to: i64) -> Vec<i64> {
    (from..to).collect()
}

/// convert_shape_to_4d.cpp:144-176 `getDimMapWithFirstGreater1DimAsC` —
/// the >4D merge map: everything before (and including) the first >1 dim
/// merges into N-ish... concretely [0, nextDimCIndex) is one group, then
/// the rest splits balanced into two (C close to H/W product).
pub fn get_dim_map_with_first_greater1_dim_as_c(shape: &[i64]) -> MergeMap {
    let max_dim = shape.len() as i64;
    // eg.
    //   1x1x1x1x1  -> 1x1x1
    //   1x3x9x16x1 -> 3x9x16
    //   2x3x4x5    -> 2x12x5
    //   2x3x4x5x6  -> 2x12x30
    let first_more_than_one = shape.iter().position(|&dim| dim > 1);
    let Some(first_more_than_one) = first_more_than_one else {
        return Vec::new();
    };

    let mut ret_mapper: MergeMap = Vec::new();
    let next_dim_c_index = (first_more_than_one + 1) as i64;
    ret_mapper.push(irange(0, next_dim_c_index));

    let mut rest: Vec<i64> = shape[next_dim_c_index as usize..].to_vec();
    // Convert shape to 2D, and make the value of 2 Dims close to each other
    let split_dim_index = get_balanced_dim_index(&rest) as i64 + next_dim_c_index;
    rest.clear();
    let _ = rest;
    ret_mapper.push(irange(next_dim_c_index, split_dim_index));
    ret_mapper.push(irange(split_dim_index, max_dim));
    ret_mapper
}

/// convert_shape_to_4d.cpp:178-184 `getDimMapGeneric`.
pub fn get_dim_map_generic(shape: &[i64]) -> MergeMap {
    if shape.len() > TARGET_TENSOR_DIM {
        get_dim_map_with_first_greater1_dim_as_c(shape)
    } else {
        get_trivial_map(shape.len())
    }
}

/// convert_shape_to_4d.cpp:203-379 `getDimMergeMapWith2Inputs` — the
/// broadcast-compatible 4D merge map for a 2-input eltwise op. Returns
/// None where the reference returns mlir::failure() (shapes not
/// convertible to a valid 4D form).
pub fn get_dim_merge_map_with_2_inputs(input1: &[i64], input2: &[i64]) -> Result<MergeMap, String> {
    let shape_size1: i64 = input1.iter().product();
    let shape_size2: i64 = input2.iter().product();
    // The large size shape is the origin input; the small one is the
    // broadcast plane.
    let (max_shape, plane_shape) = if shape_size1 > shape_size2 {
        (input1, input2)
    } else {
        (input2, input1)
    };

    // getMergeMap (convert_shape_to_4d.cpp:212-231): runs of dims whose
    // condition value matches the plane dim — such runs can merge.
    let get_merge_map =
        |full_shape: &[i64], plane_shape: &[i64], plane_condition: bool| -> MergeMap {
            let mut dim_map: MergeMap = Vec::new();
            let mut input_dims_tmp: Vec<i64> = Vec::new();
            for (i, _) in full_shape.iter().enumerate() {
                let compare_val: i64 = if plane_condition { 1 } else { full_shape[i] };
                if compare_val == plane_shape[i] {
                    input_dims_tmp.push(i as i64);
                } else {
                    if input_dims_tmp.len() > 1 {
                        dim_map.push(input_dims_tmp.clone());
                    }
                    input_dims_tmp.clear();
                }
            }
            if input_dims_tmp.len() > 1 {
                dim_map.push(input_dims_tmp);
            }
            dim_map
        };

    // calculateMergeMap (convert_shape_to_4d.cpp:252-289)
    let calculate_merge_map = |full_shape: &[i64], plane_shape: &[i64]| -> MergeMap {
        let mut merge_in_same_dims = get_merge_map(full_shape, plane_shape, false);
        let mut merge_in_plane_dims = get_merge_map(full_shape, plane_shape, true);
        let mut dims_can_merge: MergeMap = Vec::new();
        let full_shape_size = full_shape.len() as i64;
        let mut dim_index: i64 = 0;
        while dim_index < full_shape_size {
            let mut min_index = full_shape_size;
            let mut min_vector: Option<usize> = None; // 0 = plane, 1 = same

            // getMinimumIndex(mergeInPlaneDims) then (mergeInSameDims)
            for (which, dim_mapper) in [
                (0usize, &mut merge_in_plane_dims),
                (1, &mut merge_in_same_dims),
            ] {
                if !dim_mapper.is_empty() && dim_mapper[0][0] < min_index {
                    min_vector = Some(which);
                    min_index = dim_mapper[0][0];
                }
            }

            if dim_index < min_index {
                dims_can_merge.push(vec![dim_index]);
            } else {
                let which = min_vector.expect("minVector set when dimIndex >= minIndex");
                let mapper = if which == 0 {
                    &mut merge_in_plane_dims
                } else {
                    &mut merge_in_same_dims
                };
                let mut current_dims = mapper[0].clone();
                while !current_dims.is_empty() && current_dims[0] < dim_index {
                    current_dims.remove(0);
                }
                if !current_dims.is_empty() {
                    dim_index = *current_dims.last().unwrap();
                    dims_can_merge.push(current_dims);
                } else {
                    dims_can_merge.push(vec![dim_index]);
                }
                mapper.remove(0);
            }
            dim_index += 1;
        }
        dims_can_merge
    };

    // Corner case: both shapes empty (scalar) -> the empty merge map of 4.
    if max_shape.is_empty() && plane_shape.is_empty() {
        return Ok(vec![Vec::new(); 4]);
    }

    let mut dims_can_merge: MergeMap;
    if max_shape == plane_shape {
        dims_can_merge = vec![(0..max_shape.len() as i64).collect::<Vec<i64>>()];
    } else {
        dims_can_merge = calculate_merge_map(max_shape, plane_shape);
    }

    let get_group_product = |item: &MergeMapItem, shape: &[i64]| -> i64 {
        item.iter().map(|&dim| shape[dim as usize]).product()
    };
    let is_broadcast_compatible =
        |max_prod: i64, plane_prod: i64| max_prod == plane_prod || max_prod == 1 || plane_prod == 1;

    match dims_can_merge.len() {
        1 => {
            dims_can_merge = get_dim_map_generic(max_shape);
        }
        2 => {
            // expandMapTo3D (convert_shape_to_4d.cpp:331-337): split the
            // multi-dim group at the balanced index.
            let mut expand_map_to_3d = |map_it: usize, dims: &mut MergeMap| {
                let sub_shape: Vec<i64> = dims_map_sub_shape(max_shape, &dims[map_it]);
                let new_reshape_dim = get_balanced_dim_index(&sub_shape);
                let dim_tmp: Vec<i64> = dims[map_it][..new_reshape_dim].to_vec();
                dims[map_it].drain(..new_reshape_dim);
                dims.insert(map_it, dim_tmp);
            };
            // N always 1 to avoid unroll
            if dims_can_merge[1].len() > 1 {
                expand_map_to_3d(1, &mut dims_can_merge);
            } else {
                expand_map_to_3d(0, &mut dims_can_merge);
            }
        }
        3 => {
            // Add 1 at dim N to convert to 4D
        }
        4 => {
            // Direct return 4D merge map
        }
        5 => {
            // Try to reduce from 5 groups to 4 by merging adjacent
            // broadcast-compatible groups.
            let mut it = 1;
            while it != dims_can_merge.len() {
                let prev = it - 1;
                let merged_max_prod = get_group_product(&dims_can_merge[prev], max_shape)
                    * get_group_product(&dims_can_merge[it], max_shape);
                let merged_plane_prod = get_group_product(&dims_can_merge[prev], plane_shape)
                    * get_group_product(&dims_can_merge[it], plane_shape);
                if is_broadcast_compatible(merged_max_prod, merged_plane_prod) {
                    let mut merged = dims_can_merge[prev].clone();
                    merged.extend_from_slice(&dims_can_merge[it]);
                    dims_can_merge[prev] = merged;
                    dims_can_merge.remove(it);
                    if dims_can_merge.len() <= 4 {
                        break;
                    }
                } else {
                    it += 1;
                }
            }
            if dims_can_merge.len() > 4 {
                return Err("shapes not convertible to 4D (5-group merge map)".to_string());
            }
        }
        _ => return Err("shapes not convertible to 4D (merge map too large)".to_string()),
    }
    Ok(dims_can_merge)
}

fn dims_map_sub_shape(shape: &[i64], map: &[i64]) -> Vec<i64> {
    map.iter().map(|&dim| shape[dim as usize]).collect()
}

/// convert_shape_to_4d.cpp:381-446 `getDimMergeMapWith3Inputs`.
pub fn get_dim_merge_map_with_3_inputs(
    input1: &[i64],
    input_low: &[i64],
    out_low: &[i64],
) -> Result<MergeMap, String> {
    let get_dim_idx = |dims: &[i64]| -> Result<i64, String> {
        dims.iter()
            .position(|&dim| dim > 1)
            .map(|p| p as i64)
            .ok_or_else(|| "The shape size is 1, should not enter this case.".to_string())
    };
    let in_dim_index = get_dim_idx(input_low)?;
    let out_dim_index = get_dim_idx(out_low)?;

    let generate_dim_map = |mut min_index: i64, mut max_index: i64, size: i64| -> MergeMap {
        let mut merge_map: MergeMap = Vec::new();
        if min_index > 0 {
            merge_map.push(irange(0, min_index));
        }
        merge_map.push(vec![min_index]);
        min_index += 1;
        if min_index < max_index {
            merge_map.push(irange(min_index, max_index));
        }
        merge_map.push(vec![max_index]);
        max_index += 1;
        if max_index < size {
            merge_map.push(irange(max_index, size));
        }
        merge_map
    };

    let full_shape_size = input1.len() as i64;
    let merge_map_tmp = if in_dim_index < out_dim_index {
        generate_dim_map(in_dim_index, out_dim_index, full_shape_size)
    } else {
        generate_dim_map(out_dim_index, in_dim_index, full_shape_size)
    };
    let new_shape = align_shape_with_dim_map(input1, &merge_map_tmp);
    let mut merge_map_ret: MergeMap = Vec::new();
    let mut item: MergeMapItem = Vec::new();
    for (dim_idx, &size) in new_shape.iter().enumerate() {
        item.extend_from_slice(&merge_map_tmp[dim_idx]);
        if size > 1 {
            merge_map_ret.push(item.clone());
            item.clear();
        }
    }
    if !item.is_empty() {
        merge_map_ret.last_mut().unwrap().extend_from_slice(&item);
    }
    if merge_map_ret.len() > 4 {
        return Err("3-input merge map larger than 4D".to_string());
    }
    Ok(merge_map_ret)
}

/// convert_shape_to_4d.cpp:507-542 `tryAndConvert2NCEShape` — the
/// 1x1x1xM -> 1xMx1x1 channel move for Multiply (dims swap between the
/// first non-trivial dim and Dim(1); the merge-map rows swap with them).
pub fn try_and_convert_2_nce_shape(shape1: &mut [i64], shape2: &mut [i64], map: &mut MergeMap) {
    let non_trivial_shape1_dims = shape1.iter().filter(|&&d| d > 1).count();
    let non_trivial_shape2_dims = shape2.iter().filter(|&&d| d > 1).count();
    if (non_trivial_shape1_dims > 1 || non_trivial_shape2_dims > 1)
        || (non_trivial_shape1_dims == 0 && non_trivial_shape2_dims == 0)
    {
        return;
    }
    let find_first_non_trivial_dim = |shape: &[i64]| -> i64 {
        shape
            .iter()
            .position(|&d| d > 1)
            .map(|p| p as i64)
            .unwrap_or(shape.len() as i64)
    };
    let first_non_trivial_dim =
        find_first_non_trivial_dim(shape1).min(find_first_non_trivial_dim(shape2));

    // Already at DimC
    if first_non_trivial_dim == 1 {
        return;
    }
    if map.len() < 4 {
        // map.insert(map.begin(), 4 - map.size(), {}) — pad with EMPTY
        // groups at the front (an empty group = a padded 1 dim).
        let mut padded: MergeMap = vec![Vec::new(); 4 - map.len()];
        padded.append(map);
        *map = padded;
    }
    shape1.swap(1, first_non_trivial_dim as usize);
    shape2.swap(1, first_non_trivial_dim as usize);
    map.swap(1, first_non_trivial_dim as usize);
}

/// convert_shape_to_4d.cpp:544-572 `getMergedShapeAndAxes` — merge all
/// adjacent axis and non-axis dimensions (Reduce-family rank squeeze).
pub fn get_merged_shape_and_axes(input_shape: &[i64], axes: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let mut new_shape: Vec<i64> = Vec::new();
    let mut new_axes: Vec<i64> = Vec::new();

    let mut is_axis = vec![false; input_shape.len()];
    for &axis in axes {
        if axis >= 0 {
            is_axis[axis as usize] = true;
        }
    }

    new_shape.push(input_shape[0]);
    if is_axis[0] {
        new_axes.push(0);
    }

    for i in 1..input_shape.len() {
        if is_axis[i - 1] == is_axis[i] {
            *new_shape.last_mut().unwrap() *= input_shape[i];
        } else {
            new_shape.push(input_shape[i]);
            if is_axis[i] {
                new_axes.push(new_shape.len() as i64 - 1);
            }
        }
    }

    (new_shape, new_axes)
}

/// convert_shape_to_4d.cpp:2661-2711 `expandSoftmaxTo4DShape`.
pub fn expand_softmax_to_4d_shape(input_shape: &[i64], axis: i64) -> (Vec<i64>, i64) {
    let rank = input_shape.len() as i64;
    let is_single_dim_softmax =
        || (0..rank as usize).all(|ind| input_shape[ind] == 1 || ind as i64 == axis);
    let is_two_dim_axis_last_softmax = || rank == 2 && axis == rank - 1;

    let mut new_input_shape: Vec<i64> = Vec::new();
    let mut new_axis = axis;
    let mut add_dims = TARGET_TENSOR_DIM as i64 - rank;
    if is_single_dim_softmax() || is_two_dim_axis_last_softmax() {
        new_input_shape = vec![1i64; add_dims as usize];
        for &d in input_shape {
            new_input_shape.push(d);
        }
        new_axis = axis + add_dims;
    } else {
        // set batch = 1 and enable more axis to split
        if input_shape[0] != 1 {
            new_input_shape.push(1);
            add_dims -= 1;
            new_axis += 1;
        }
        for &d in input_shape {
            new_input_shape.push(d);
        }
        for _ in 0..add_dims {
            new_input_shape.push(1);
        }
    }
    (new_input_shape, new_axis)
}

/// convert_shape_to_4d.cpp:2713-2748 `getNewSoftmaxParam`.
pub fn get_new_softmax_param(
    input_shape: &[i64],
    mut axis: i64,
) -> Result<(Vec<i64>, i64), String> {
    if axis < 0 {
        axis += input_shape.len() as i64;
    }
    let rank = input_shape.len() as i64;
    if rank < TARGET_TENSOR_DIM as i64 {
        return Ok(expand_softmax_to_4d_shape(input_shape, axis));
    }
    let mut non_trivial_shape = vec![1i64, 1, 1];
    let mut new_axis: i64 = 1;
    for i in 0..rank {
        if i < axis {
            non_trivial_shape[0] *= input_shape[i as usize];
        } else if i == axis {
            non_trivial_shape[1] = input_shape[i as usize];
        } else {
            non_trivial_shape[2] *= input_shape[i as usize];
        }
    }
    if non_trivial_shape[0] == 1 && axis != 0 {
        non_trivial_shape.remove(0);
        new_axis -= 1;
    }
    if *non_trivial_shape.last().unwrap() == 1 && axis != rank - 1 {
        non_trivial_shape.pop();
    }
    Ok(expand_softmax_to_4d_shape(&non_trivial_shape, new_axis))
}

/// VPU::NCEInvariant::getAlignment (dialect/VPU/utils/nce_invariant.cpp:135-138):
/// max(128 bits / elem bits, 16).
pub fn nce_alignment(elem_bits: u32) -> i64 {
    std::cmp::max(128 / elem_bits as i64, 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_dim_index() {
        // The algorithm's split point: [128] -> 1 (whole shape is "front").
        assert_eq!(get_balanced_dim_index(&[128]), 1);
        // 2x3x4x5: dimH grows 2,6 vs dimW 5,20 -> front=2 (2x3 | 4x5)
        assert_eq!(get_balanced_dim_index(&[2, 3, 4, 5]), 2);
    }

    #[test]
    fn dim_map_with_first_greater1_dim_as_c_examples() {
        // The reference's own worked examples (cpp:148-157).
        let cases: Vec<(&[i64], MergeMap)> = vec![
            (&[1, 1, 1, 1, 1], vec![]),
            (&[1, 3, 9, 16, 1], vec![vec![0, 1], vec![2], vec![3, 4]]),
            (&[3, 9, 16, 1, 1], vec![vec![0], vec![1], vec![2, 3, 4]]),
            (&[3, 9, 1, 1, 16], vec![vec![0], vec![1, 2, 3], vec![4]]),
            // 2x3x4x5 -> 2x12x5: balanced split of [3,4,5] is front=2
            (&[2, 3, 4, 5], vec![vec![0], vec![1, 2], vec![3]]),
        ];
        for (shape, expect) in cases {
            assert_eq!(
                get_dim_map_with_first_greater1_dim_as_c(shape),
                expect,
                "{shape:?}"
            );
        }
    }

    #[test]
    fn align_shape_to_4d_pads_leading_ones() {
        assert_eq!(
            align_shape_to_4d(&[4, 128], &get_trivial_map(2), false),
            vec![1, 1, 4, 128]
        );
        // extendOnH: 1x512x28 -> 1x512x1x28
        let mut s = vec![1, 512, 28];
        align_shape_to_reference_shape_size(4, &mut s, true).unwrap();
        assert_eq!(s, vec![1, 512, 1, 28]);
    }

    #[test]
    fn merge_map_2_inputs_examples() {
        // The reference's own examples (cpp:240-251). NOTE: the comments
        // describe the INTERMEDIATE calculateMergeMap output; a 1-group
        // result then takes case 1 (cpp:326-329) which REPLACES it with
        // getDimMapGeneric(maxShape).
        // Merge in plane: 4x3x13x13x2 vs 1x1x1x1x1 -> one group -> case 1
        // -> the generic >4D map of [4,3,13,13,2]
        let m = get_dim_merge_map_with_2_inputs(&[4, 3, 13, 13, 2], &[1, 1, 1, 1, 1]).unwrap();
        assert_eq!(m, vec![vec![0], vec![1, 2], vec![3, 4]]);
        // Same dims: identical shapes -> one group -> case 1 as well
        let m = get_dim_merge_map_with_2_inputs(&[4, 3, 13, 13, 2], &[4, 3, 13, 13, 2]).unwrap();
        assert_eq!(m, vec![vec![0], vec![1, 2], vec![3, 4]]);
        // Mixed: 4x3x13x13x2 vs 1x1x13x13x2 -> [0,1] + [2,3,4] ... which
        // case 2 (cpp:330-345) then splits at the balanced index of
        // [13,13,2] (=1) -> [[0,1],[2],[3,4]].
        let m = get_dim_merge_map_with_2_inputs(&[4, 3, 13, 13, 2], &[1, 1, 13, 13, 2]).unwrap();
        assert_eq!(m, vec![vec![0, 1], vec![2], vec![3, 4]]);
        // Mixed: 1x2x3x4x5x6 vs 1x2x1x4x5x1 -> the cpp:250-251 grouping
        // (mergeInPlane keeps only runs > 1, so the same-dim runs
        // [0,1]/[3,4] drive the map; single non-run dims stay alone).
        let m = get_dim_merge_map_with_2_inputs(&[1, 2, 3, 4, 5, 6], &[1, 2, 1, 4, 5, 1]).unwrap();
        assert_eq!(m, vec![vec![0, 1], vec![2], vec![3, 4], vec![5]]);
        // The corpus' 2D matmul: [4,128] x [128,8] -> [[0],[],[1]]
        let m = get_dim_merge_map_with_2_inputs(&[4, 128], &[128, 8]).unwrap();
        assert_eq!(m, vec![vec![0], vec![], vec![1]]);
        // Same-shape 2D: [[0],[1]]
        let m = get_dim_merge_map_with_2_inputs(&[8, 128], &[8, 128]).unwrap();
        assert_eq!(m, vec![vec![0], vec![1]]);
        // mnist bias: [1,8,28,28] vs [1,8,1,1] -> [[0,1],[2],[3]] (3
        // groups; case 2 splits the [2,3] plane run at the balanced index
        // of [28,28]) — alignShapeTo4D then pads to
        // [1,8,28,28] / [1,8,1,1].
        let m = get_dim_merge_map_with_2_inputs(&[1, 8, 28, 28], &[1, 8, 1, 1]).unwrap();
        assert_eq!(m, vec![vec![0, 1], vec![2], vec![3]]);
    }

    #[test]
    fn nce_alignment_is_16_for_corpus_types() {
        assert_eq!(nce_alignment(16), 16);
        assert_eq!(nce_alignment(32), 16);
    }

    #[test]
    fn softmax_param_examples() {
        // expandSoftmaxTo4DShape's own examples (cpp:2663-2669).
        assert_eq!(
            expand_softmax_to_4d_shape(&[1, 51], 1),
            (vec![1, 1, 1, 51], 3)
        );
        assert_eq!(
            expand_softmax_to_4d_shape(&[32, 10], 0),
            (vec![1, 32, 10, 1], 1)
        );
        assert_eq!(
            expand_softmax_to_4d_shape(&[1, 32, 10], 1),
            (vec![1, 32, 10, 1], 1)
        );
    }
}
