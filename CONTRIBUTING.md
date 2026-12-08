# Contributing

Start with the offline demo and the local checks in the README. Reproduce defects with mock providers or synthetic media before involving a paid service.

Keep the component boundaries intact. A change to rendering should not silently regenerate saved narration; a cache change should explain how stale inputs are invalidated. Include the commands and observed result in a pull request.

Do not commit credentials, model weights, downloaded upstream projects, production media or local channel profiles. Run the publication check and relevant existing tests. GPU validation is a separate, explicitly authorized operation.

This portfolio snapshot does not grant a general-purpose licence to original code. Discuss intended reuse with the repository owner. Separately attributed upstream material retains its own terms.
