# Converged Shooting Solutions Can Command the Wrong Throttle

**Niccolò Lucioli** · [ORCID](https://orcid.org/0009-0002-6012-442X) · [Manuscript PDF](Switching_Verification.pdf) · [LaTeX source](main.tex)

inputs/campaign/ holds the five original solver checkpoints. inputs/solver/ contains the campaign verifier and its local import dependencies. inputs/apophis_phase1_complete/data/configurations.csv supplies the propulsion configuration lookup.

From this directory, reproduce the manuscript in order:

    python run.py
    python diagnose.py
    python tables.py
    python figure.py
    tectonic main.tex

The verifier runs each checkpoint in a separate temporary directory, attaches model and target checks, and writes the combined results to results/switches.json. The two accepted states pass. Both the base-family negative control and the at-target continuation for case 239 satisfy the equation-closure tolerance and fail the switch-sign test. The coast-removed seed is an earlier, off-target state. Historical MATLAB physical-replay numbers are identified as historical in the paper.

The tested verifier used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and CasADi 3.7.2 with a C compiler for its JIT kernel. Use Matplotlib for plotting and Tectonic for PDF generation. SHA256SUMS.txt lists the hashes of all distributed files except itself.

## Rebuild, diagnose and regenerate the repair

For a publication rebuild from the archived results, run tables.py, figure.py and Tectonic. To refresh the data first, run run.py followed by diagnose.py, then rebuild. diagnose.py repeats the interior/boundary search with 65 samples per shooting segment and checks the velocity-costate transformation by complex-step differentiation. The profiles and extremum locations for the local repair figure are in results/locations.json.

To regenerate the Case 239 repair from its rejected at-target checkpoint, supply a fresh output directory outside this supplement.

    python repair239.py ../case239-rerun

The directory receives the Newton/continuation logs, the new binary endpoint and its verifier report. results/regenerated239.json is the report from a successful regeneration in the preparation of this paper. This experiment starts from the supplied checkpoint. Full-campaign generation from mission inputs and regeneration of the historical 230 repair are outside its scope. For cross-platform comparison require the same five verdicts, a 911-arc reconstructed endpoint, each original gate and the same interior-versus-boundary diagnosis on the archived pair. Last-digit differences in switch-equation closure are expected.

The v7 campaign manuscript of 20 November 2026 is separate from the public benchmark. The latter is the v1.0.0 archive sickn33/first-exit-reachability-barriers-v1.0.0.zip at [Zenodo](https://doi.org/10.5281/zenodo.24650146), with the manuscript Certified_Low_Thrust_Escape_Reachability_Barriers.pdf.

## Independent problem specification

The executable compares the candidate with a separate physical specification. The two JSON specifications in inputs/problems/ encode the target-grid entries 230 and 239, the eight-HERMeS row of the archived hardware table and the sphere and time penalty in the barrier manuscript. They are expressed in physical units. The fixed Earth gravity and normalization radius are specified in Section 2 of the note. For a new checkpoint, choose the expected specification independently of that file. For example, from this supplement:

    APOPHIS_CAMPAIGN_DIR=/path/to/output python inputs/solver/certify_ms.py /absolute/path/to/candidate.npz --problem inputs/problems/case239.json
    python test_problem_spec.py

Create the output directory first. For the five original arrays the one-argument form resolves a frozen SHA-256 index. A new input requires an explicit specification. Missing optional historical metadata are reported. The propagated terminal energy must be within 1e-6 km²/s² of the external target, and any supplied target metadata must also agree. Boundary/continuity residuals still describe the equations of the candidate's shooting problem, including the off-target seed. The verdict field is now numerical_PMP_checks_passed (previously continuous_PMP_passed). JSON files at the historical release retain their original schema.

The numerical and rendering versions are recorded in [environment.json](environment.json). Use `shasum -a 256 -c SHA256SUMS.txt` from the extracted directory to check the release before regenerating files.
