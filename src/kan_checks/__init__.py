"""Reference-only checks for protocol D33 on small synthetic cases.

REFERENCE ONLY. Nothing in this package runs GPT-2, real data, KAN kernels,
or the stage-2 trainer. Passing ``tests/test_d33.py`` shows that (a) the
reference implementations here behave as the protocol specifies on toy
inputs, and (b) most check functions catch deliberately broken variants.
``check_bitwise_determinism`` and some assertion branches have no broken variant.
It does **not** show that D33 is satisfied. D33 is satisfied only when the
production code passes the corresponding checks on GPT-2 (D33 lists them as
"mandatory tests before experiments").

Coverage (items numbered as in docs/protocol.md D33):

====  ==============================================  ==========================  ====================================
Item  What the reference covers here                   Module                      Still needed for D33 (production)
====  ==============================================  ==========================  ====================================
1     not covered (owned elsewhere)                    --                          GPT-2 identity swap, KL < 1e-6
2     alpha=0, one block: in-model MSE == offline      inmodel                     real extraction shards vs the real
      MSE from hook-captured pairs (toy GPT)                                       stage-2 slot on GPT-2, fp32
3     MSE path local, KL path == plain substitution,   inmodel                     same checks on the real trainer,
      only student tensors change                                                  KAN students, 3-block cells
4     trainable counter, tied/frozen/buffers; D3       budget                      every student family incl. KAN
      numbers; MLP row of the width table                                          internals (students.md table)
5     KL closed form, float64 reference, gradient,     kl                          production KL on GPT-2 vocab,
      mask, detach; chunked == unchunked                                           bf16-autocast path if used (D1)
6     accumulation == full batch incl. unequal         accumulation                production loop, real batch shape
      valid counts and clipping once per update                                    (D19), m0/k0 normalisation
7     D25 windows score each target once; brute-force  evaluator                   real tokenizer, WikiText articles,
      reference; HF recipe coverage and one-window                                 HF recipe within tolerance and
      equality; LAMBADA greedy rule two ways                                       lm-eval-harness on S2-val (dev data)
8     not covered (owned elsewhere)                    --                          pool manifests
9     FlopCounterMode 2mnk; MLP train step ==          flops                       frozen D21 cost table, KAN basis
      analytic; toy forward full/truncated; A2 match                               ops, checkpoint recompute, wall time
10    resume == uninterrupted (model, optimiser,       repro                       real checkpoints on the GPU device,
      scheduler, all RNG); A1 == A2 prefix                                         real data stream position
11    same seed -> bitwise state, across processes     repro                       on the A100 / 1660 Ti with CUDA
      and PYTHONHASHSEED; named RNG streams                                        deterministic settings
====  ==============================================  ==========================  ====================================

For items 3 and 5 the loss mask excludes position 0, but the toy student
slot and plain substitution both omit the D6 cached teacher bypass. Add
that bypass to the reference paths before comparing production gradients.
Later tokens can attend to position 0 even when its loss is masked.
The toy also omits D8 input standardisation and output scaling. Use the
same frozen training statistics in both paths and undo output scaling
before computing losses or inserting a production student.

The toy runs two student forwards for mixed losses and rounds an A2 tie
down. Neither choice is fixed by D21. Review both before production use.

Limits common to all items: CPU only (CUDA, bf16 and TF32 paths are not
exercised on the laptop), float64 toy models with tiny dimensions, no KAN
student families, no Hugging Face code. Tolerances chosen for float64 do not
transfer to fp32 or bf16 on GPU.

Import with ``PYTHONPATH=src``.
"""

REFERENCE_ONLY = True

__all__ = ["accumulation", "budget", "evaluator", "flops", "inmodel", "kl", "repro", "toy"]
