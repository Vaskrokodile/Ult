import Formal

/-!
  VerifyAll.lean — Prints exact kernel axiom dependencies for every ULT theorem.
  Verified automatically by `scripts/verify_lean_proofs.py` (ZERO sorry/admit/native_decide/custom axioms).
-/
#print axioms Ult.Formal.Common.mul_le_max_of_le_div
#print axioms Ult.Formal.Common.sub_guard_add_le
#print axioms Ult.Formal.Common.ceilDiv_mul_ge
#print axioms Ult.Formal.Common.alignUp_ge
#print axioms Ult.Formal.Common.alignUp_mod_zero
#print axioms Ult.Formal.Common.idx2d_lt
#print axioms Ult.Formal.Common.idx2d_inj
#print axioms Ult.Formal.Common.idx3d_lt
#print axioms Ult.Formal.Common.idx3d_inj
#print axioms Ult.Formal.Common.tile_partition_bijection
#print axioms Ult.Formal.Common.byteU8_and
#print axioms Ult.Formal.Common.byteU8_or
#print axioms Ult.Formal.Common.byteU8_xor
#print axioms Ult.Formal.Common.swar_add_no_carry_u8x4
#print axioms Ult.Formal.Common.dp4a_s32_add_acc
#print axioms Ult.Formal.Common.dp4a_s32_bound
#print axioms Ult.Formal.Common.warp_xor_butterfly_eq_sum
#print axioms Ult.Formal.Common.warp_4lane_group_sum
#print axioms Ult.Formal.Common.exp2Rat_zero
#print axioms Ult.Formal.Common.exp2Rat_pos
#print axioms Ult.Formal.Common.exp2Rat_add
#print axioms Ult.Formal.Common.exp2Rat_sub_cancel

#print axioms Ult.Formal.BitExactMarlin.lop3_0xEA_truth_table
#print axioms Ult.Formal.BitExactMarlin.mask_bias_disjoint
#print axioms Ult.Formal.BitExactMarlin.lop3_extract_lo_lane
#print axioms Ult.Formal.BitExactMarlin.lop3_extract_hi_lane
#print axioms Ult.Formal.BitExactMarlin.marlin_bias_fp16_fields
#print axioms Ult.Formal.BitExactMarlin.marlin_decode_exact
#print axioms Ult.Formal.BitExactMarlin.marlin_center_sub_exact
#print axioms Ult.Formal.BitExactMarlin.marlin_zero_point_fold
#print axioms Ult.Formal.BitExactMarlin.marlin_nibble_pair_extract

#print axioms Ult.Formal.QuantBijections.w2_g128_prescale_identity
#print axioms Ult.Formal.QuantBijections.w2_g128_levels
#print axioms Ult.Formal.QuantBijections.q4k_scale_hi_fits_6bits
#print axioms Ult.Formal.QuantBijections.q4k_branchless_hi2_equiv
#print axioms Ult.Formal.QuantBijections.q5k_reconstruct_exact
#print axioms Ult.Formal.QuantBijections.q6k_reconstruct_exact
#print axioms Ult.Formal.QuantBijections.q4k_4lane_mapping_bijection
#print axioms Ult.Formal.QuantBijections.m4_weight_reuse_linearity
#print axioms Ult.Formal.QuantBijections.q6_sub32_add_xor_equiv
#print axioms Ult.Formal.QuantBijections.lm_head_sm_aligned_wave_cover

#print axioms Ult.Formal.MegakernelInvariants.row_partition_covers
#print axioms Ult.Formal.MegakernelInvariants.row_partition_disjoint
#print axioms Ult.Formal.MegakernelInvariants.act_cache_8192_in_bounds
#print axioms Ult.Formal.MegakernelInvariants.act_cache_smem_bytes
#print axioms Ult.Formal.MegakernelInvariants.shortconv_slot_in_bounds
#print axioms Ult.Formal.MegakernelInvariants.shortconv_taps_distinct
#print axioms Ult.Formal.MegakernelInvariants.shortconv_hist_no_alias
#print axioms Ult.Formal.MegakernelInvariants.shortconv_tap6_aliases_cur_slot
#print axioms Ult.Formal.MegakernelInvariants.sense_barrier_not_last_preserves_sense
#print axioms Ult.Formal.MegakernelInvariants.sense_barrier_flip_implies_all_published
#print axioms Ult.Formal.MegakernelInvariants.sense_barrier_iter_parity
#print axioms Ult.Formal.MegakernelInvariants.ticket_barrier_progress
#print axioms Ult.Formal.MegakernelInvariants.ticket_barrier_targets_strict_mono
#print axioms Ult.Formal.MegakernelInvariants.sense_barrier_flip_ne
#print axioms Ult.Formal.MegakernelInvariants.sense_barrier_flip_involutive
#print axioms Ult.Formal.MegakernelInvariants.sense_barrier_last_arriver_unique
#print axioms Ult.Formal.MegakernelInvariants.smem_q8_soa_8192_fits_48k
#print axioms Ult.Formal.MegakernelInvariants.smem_q8_soa_4608_fits_8cta
#print axioms Ult.Formal.MegakernelInvariants.lm_head_28sm_grid_balanced
#print axioms Ult.Formal.MegakernelInvariants.ping_pong_read_write_disjoint
#print axioms Ult.Formal.MegakernelInvariants.megakernel_chained_replay_sense_safe

#print axioms Ult.Formal.AttentionAndSpeculative.splitk_merge_assoc
#print axioms Ult.Formal.AttentionAndSpeculative.splitk_merge_comm
#print axioms Ult.Formal.AttentionAndSpeculative.flash_merge_assoc
#print axioms Ult.Formal.AttentionAndSpeculative.flash_merge_comm
#print axioms Ult.Formal.AttentionAndSpeculative.flash_merge_den_pos
#print axioms Ult.Formal.AttentionAndSpeculative.flash_opt_merge_monoid
#print axioms Ult.Formal.AttentionAndSpeculative.flash_unscaled_ratio_invariant
#print axioms Ult.Formal.AttentionAndSpeculative.flash_stage1_fold_eq_stage2_global_max
#print axioms Ult.Formal.AttentionAndSpeculative.qsa_tail_in_bounds
#print axioms Ult.Formal.AttentionAndSpeculative.qsa_tail_unique
#print axioms Ult.Formal.AttentionAndSpeculative.qsa_head_tail_disjoint
#print axioms Ult.Formal.AttentionAndSpeculative.verifyDraft_exact_equivalence
#print axioms Ult.Formal.AttentionAndSpeculative.verifyDraft_progress_bounds
#print axioms Ult.Formal.AttentionAndSpeculative.kv_head_major_offset_in_bounds
#print axioms Ult.Formal.AttentionAndSpeculative.kv_head_major_offset_injective
#print axioms Ult.Formal.AttentionAndSpeculative.kv_head_major_token_contiguous
#print axioms Ult.Formal.AttentionAndSpeculative.gqa_group_partition_bijection
#print axioms Ult.Formal.AttentionAndSpeculative.gqa_persistent_bid_split_bijection
#print axioms Ult.Formal.AttentionAndSpeculative.splitk_active_chunks_cover_and_disjoint

#print axioms Ult.Formal.CubinAbiAndBounds.ult_mega_op_size_and_alignment
#print axioms Ult.Formal.CubinAbiAndBounds.grid_ceil_covers
#print axioms Ult.Formal.CubinAbiAndBounds.gguf_u64_mul_no_overflow
#print axioms Ult.Formal.CubinAbiAndBounds.gguf_u64_span_safe
#print axioms Ult.Formal.CubinAbiAndBounds.gguf_span_safe
#print axioms Ult.Formal.CubinAbiAndBounds.alignUp_ge
#print axioms Ult.Formal.CubinAbiAndBounds.alignUp_mod_zero
#print axioms Ult.Formal.CubinAbiAndBounds.cp_async_tile_16b_aligned
#print axioms Ult.Formal.CubinAbiAndBounds.gemv_m4_out_in_bounds
#print axioms Ult.Formal.CubinAbiAndBounds.avx2_chunk32_covers
#print axioms Ult.Formal.CubinAbiAndBounds.l2_persist_window_clamped
#print axioms Ult.Formal.CubinAbiAndBounds.two_stage_argmax_exact

#print axioms Ult.Formal.QuantVecdotEquiv.q4k_swar_scales_mins_bit_exact
#print axioms Ult.Formal.QuantVecdotEquiv.q6_sub32_i8x4_bit_exact_no_carry
#print axioms Ult.Formal.QuantVecdotEquiv.q6k_soa_row_layout_aligned_and_disjoint
#print axioms Ult.Formal.QuantVecdotEquiv.q6k_4lane_mapping_bijection_and_embed_equiv
#print axioms Ult.Formal.QuantVecdotEquiv.dp4a_q4k_q6k_i32_no_overflow
#print axioms Ult.Formal.QuantVecdotEquiv.q4k_8lane_subwarp_k1024_covers

#print axioms Ult.Formal.RopeLutAndRotation.rope_lut_index_bounds_and_injective
#print axioms Ult.Formal.RopeLutAndRotation.rope_neox_pairing_involution
#print axioms Ult.Formal.RopeLutAndRotation.rope_rotation_norm_preserving
#print axioms Ult.Formal.RopeLutAndRotation.rope_relative_position_dot_invariance
#print axioms Ult.Formal.RopeLutAndRotation.rope_rotation_inverse
#print axioms Ult.Formal.RopeLutAndRotation.swa_window_range_bounds
#print axioms Ult.Formal.RopeLutAndRotation.shortconv_ring_buffer_layout_bijection

#print axioms Ult.Formal.BpeAndGgufSafety.bufreader_read_str_u64_safe
#print axioms Ult.Formal.BpeAndGgufSafety.gguf_array_skip_and_recursion_safe
#print axioms Ult.Formal.BpeAndGgufSafety.gpt2_byte_unicode_utf8_bound
#print axioms Ult.Formal.BpeAndGgufSafety.bpe_merge_strict_length_decrease
#print axioms Ult.Formal.BpeAndGgufSafety.bpe_merge_preserves_bytes

#print axioms Ult.Formal.PrefillGemmAndCausal.fused_qkv_slice_disjoint_and_covers
#print axioms Ult.Formal.PrefillGemmAndCausal.prefill_tc_cta_warp_mma_in_bounds
#print axioms Ult.Formal.PrefillGemmAndCausal.prefill_tc_cta_warp_mma_injective
#print axioms Ult.Formal.PrefillGemmAndCausal.causal_tile_skip_sound_and_complete
#print axioms Ult.Formal.PrefillGemmAndCausal.causal_pair_count_exact
#print axioms Ult.Formal.PrefillGemmAndCausal.batch_m4_prefill_chunk_covers

#print axioms Ult.Formal.SpeculativeKvRollback.speculative_verify_kv_exact_state
#print axioms Ult.Formal.SpeculativeKvRollback.paged_kv_rollback_block_table_safe
#print axioms Ult.Formal.SpeculativeKvRollback.shortconv_rollback_snapshot_exact

#print axioms Ult.Formal.ServerAndPrefixCache.http_body_cap_safe
#print axioms Ult.Formal.ServerAndPrefixCache.prefix_cache_lcp_bounds
#print axioms Ult.Formal.ServerAndPrefixCache.prefix_cache_lcp_exact_match
#print axioms Ult.Formal.ServerAndPrefixCache.json_escape_reserve_bound
#print axioms Ult.Formal.ServerAndPrefixCache.sha256_padded_len_valid

#print axioms Ult.Formal.PrefillTcQuants.q4k_tc_subblock_in_bounds
#print axioms Ult.Formal.PrefillTcQuants.q4k_tc_subblock_injective
#print axioms Ult.Formal.PrefillTcQuants.q4k_nibble_s8_nonneg_exact
#print axioms Ult.Formal.PrefillTcQuants.q6k_tc_scale_and_elem_in_bounds
#print axioms Ult.Formal.PrefillTcQuants.q6k_tc_scale_and_elem_injective
#print axioms Ult.Formal.PrefillTcQuants.q6k_centered_fits_s8
#print axioms Ult.Formal.PrefillTcQuants.prefill_chunk256_covers
#print axioms Ult.Formal.PrefillTcQuants.prefill_tc_cp_async_16b_aligned
#print axioms Ult.Formal.PrefillTcQuants.shortconv_chunk_ring_slot_congruence
#print axioms Ult.Formal.PrefillTcQuants.shortconv_chunk_ring_last_slot_eq
#print axioms Ult.Formal.PrefillTcQuants.flash_prefill_bq8_covers
#print axioms Ult.Formal.PrefillTcQuants.prefill_tc_smem_fits_48k
#print axioms Ult.Formal.PrefillTcQuants.q4k_prescaled_pair_equiv
#print axioms Ult.Formal.PrefillTcQuants.q6k_prescaled_equiv
#print axioms Ult.Formal.PrefillTcQuants.smem_a_stride304_bank_free
#print axioms Ult.Formal.PrefillTcQuants.q6k_ql_xor_swizzle_bank_free
#print axioms Ult.Formal.PrefillTcQuants.q6k_qh_pair_xor_swizzle_bijective
#print axioms Ult.Formal.PrefillTcQuants.swiglu_bn64_q8_block_alignment
#print axioms Ult.Formal.PrefillTcQuants.swiglu_epilogue_smem_alias_safe
#print axioms Ult.Formal.PrefillTcQuants.wave1_tc_smem_2blocks_per_sm
#print axioms Ult.Formal.PrefillTcQuants.l2_cta_swizzle_bijective
#print axioms Ult.Formal.PrefillTcQuants.qkv_gate_tile_partition_bijective
#print axioms Ult.Formal.PrefillTcQuants.shortconv_subchunk_overlap_exact
#print axioms Ult.Formal.PrefillTcQuants.shortconv_commit_from_bcx_safe
#print axioms Ult.Formal.PrefillTcQuants.swiglu_bn64_tail_guard
#print axioms Ult.Formal.PrefillTcQuants.gqa_head_pair_same_kv
#print axioms Ult.Formal.PrefillTcQuants.prefill_chunk512_covers
#print axioms Ult.Formal.PrefillTcQuants.flash_tc_16x8x16_frag_bijection
#print axioms Ult.Formal.PrefillTcQuants.flash_tc_kv_pingpong_hazard_free
#print axioms Ult.Formal.PrefillTcQuants.flash_tc_smem_fits_100k_2cta
#print axioms Ult.Formal.PrefillTcQuants.prescale_q4k_parallel_partition

#print axioms Ult.Formal.SpeculativeTreeCascade.win_path_ge_index
#print axioms Ult.Formal.SpeculativeTreeCascade.kv_compact_ascending_alias_free
#print axioms Ult.Formal.SpeculativeTreeCascade.tree_anc_mask_fits_u8
#print axioms Ult.Formal.SpeculativeTreeCascade.tree_depth_le_index
#print axioms Ult.Formal.SpeculativeTreeCascade.tree_conv_commit_slot_in_bounds
#print axioms Ult.Formal.SpeculativeTreeCascade.verifyTree_exact_step_equivalence
#print axioms Ult.Formal.SpeculativeTreeCascade.valid_tree_child_chain_is_winning_path
#print axioms Ult.Formal.SpeculativeTreeCascade.shortconv_tree_ascending_tap_in_bounds_and_ring_equiv
#print axioms Ult.Formal.SpeculativeTreeCascade.commit_kv_skip_identity
#print axioms Ult.Formal.SpeculativeTreeCascade.commit_gpu_pos_bounds
#print axioms Ult.Formal.SpeculativeTreeCascade.double_buffer_slot_disjoint
#print axioms Ult.Formal.SpeculativeTreeCascade.ktiled_m8_block_visit_bijection
#print axioms Ult.Formal.SpeculativeTreeCascade.priority_tree_step_preserves_valid
#print axioms Ult.Formal.SpeculativeTreeCascade.spec_draft_breakeven_bound
#print axioms Ult.Formal.SpeculativeTreeCascade.swiz_q8_64_bijective_and_bank_free
#print axioms Ult.Formal.SpeculativeTreeCascade.swiz_q8_32_bijective_and_bank_free
#print axioms Ult.Formal.SpeculativeTreeCascade.swiz_q8_64_int4_bijective_and_bank_free
#print axioms Ult.Formal.SpeculativeTreeCascade.bandit_per_width_isolation
#print axioms Ult.Formal.SpeculativeTreeCascade.bf16_rne_branchless_equiv
