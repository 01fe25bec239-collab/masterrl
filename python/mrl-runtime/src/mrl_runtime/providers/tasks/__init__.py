"""Built-in tasks that call AI providers: ``judge_label`` (AI labels for pairwise feedback)
and ``generate`` (answers from a provider). Both serve the ``GENERATE`` job kind and run in the
``fetch`` sandbox: network to the provider, the provider's key as the job's only credential."""
