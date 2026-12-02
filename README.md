# diffusion-psych

Classic human categorization effects (Medin & Schaffer 1978, Hayes-Roth & Hayes-Roth 1977, Smith & Minda 1998,
Shepard, Hovland & Jenkins 1961, basic level) re-instantiated with naturalistic, physically defined stimuli
(MPI3D-real photographs), and simulated with a diffusion model that "develops" on the stimulus world and then
learns each experiment's categories trial by trial, side by side with Cobweb (cobweb-psych).

See docs/PLAN.md (design), docs/ISSUES.md (open decisions), docs/PRIOR_ART.md.

Layout: dpsych/ (data, designs, U-Net/EDM, learner), scripts/ (env, training, experiments), tests/.
Env: /coc/flash10/ksingara3/miniconda3/envs/dpsych (call its python directly). Compute nodes only.
