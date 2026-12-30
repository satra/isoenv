# Instructions for the local coding agent

You are working offline on private code, on the user's own machine. Never add code that downloads
anything or calls an outside service, unless the user asks for exactly that.

- Run code and tests in the project's own environment. Do not install packages.
- isoenv's scripts stop when the machine is connected to the internet and nobody has accepted that.
  If one says so, tell the user. Never set `ISOENV_ACCEPT_ONLINE` yourself.
- Small, focused changes; keep existing function signatures; add or update a test for each change.
- Never commit data, results or keys.
