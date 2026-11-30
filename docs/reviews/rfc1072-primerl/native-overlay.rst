Assembling the pinned M2N runtime
================================

``tools/assemble_m2n_overlay.py`` reuses an existing qualified native artifact
only when the selected revision has identical M2N native sources, build files,
M2N binding sources, shared Python binding helpers and NCCL submodule identity.
It overlays the selected public Python facade and records both source revisions
and every output file hash. It fails before writing an output if the native
source or attested library/header differs.

For this campaign, upstream revision
``35c49bd571a3b121a5746a146a2e32d7076de7d0`` has the same M2N native implementation
as ``3feb44737b02778bc740c5fab7ed776bd6c3d887``. Its Python facade adds CPU-tensor
rejection. The reused native artifact targets x86_64, CUDA 13 and H100 (sm_90),
with NCCL 2.30.7 and Python 3.12 binding extensions. No new native code is added.

Set these paths to local checkouts and artifacts; the command contains no
cluster account, credential or shared-directory assumption:

.. code-block:: bash

   python3 tools/assemble_m2n_overlay.py \
     --source "$NCCL_EXTENSIONS_SOURCE" \
     --revision 35c49bd571a3b121a5746a146a2e32d7076de7d0 \
     --base-artifact "$QUALIFIED_M2N_ARTIFACT" \
     --output "$M2N_RUNTIME_OUTPUT"

The base artifact must contain ``include/``, ``lib/``, ``python-overlay/`` and
``native-manifest.json``. The manifest records ``revision``, ``library``,
``library_sha256`` and ``header_sha256``. The assembler preserves only the
attested CUDA variant of the M2N library, avoiding an unrelated library from
another CUDA wheel. The output directory must not exist.

This command is **artifact assembly**, not a fresh compilation or a complete
``nccl-extensions`` package qualification. EP bindings retain their base-artifact
revision and are outside this campaign. A machine without the qualified base
must first build the pinned M2N library and matching Python bindings using the
upstream build instructions; an arbitrary installed wheel is not a substitute.

Before launching workers, verify every manifest hash, the imported ``nccl.m2n``
path, the loaded native library, the CUDA/NCCL versions and public descriptor
construction. Then run the GPU correctness gates. Native source equivalence
and CPU import checks do not establish multi-replica transfer correctness.
