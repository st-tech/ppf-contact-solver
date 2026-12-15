# 🔍 LLM Transparency

This page describes how LLMs were (and continue to be) used on this project,
so you can weigh the docs and add-on code in context. For the README,
docstrings, notebooks, and paper, see the repository-wide
[LLM Transparency](https://github.com/st-tech/ppf-contact-solver/blob/main/articles/llm_transparency.md)
article.

## Documentation, Screenshots, and Diagrams

An LLM produced all text, screenshots, and diagrams in this documentation, and
the test simulations behind them. It worked under iterative human direction,
and the results were then reviewed. It drives Blender and the solver through the
add-on's bundled [MCP server](integrations/mcp.md).

The LLM is an authoring tool, **not a fully autonomous author**. Planning,
steering, and checking claims against the running add-on still take human
effort. The documentation comes from a semi-automatic pipeline, not from one
pass. The pipeline needs human attention at every iteration, and its output is reviewed carefully.

The two MCP clips in the [Gallery](gallery.md#from-prompt-to-simulation-via-mcp)
show an LLM agent using the same server, with their prompts published there.
This page does not cover the other Gallery scenes or the
[Video Tutorials](tutorial.md).

## Add-on Code

The add-on was started with GitHub Copilot. Claude Code and Codex did nearly
all later coding under the author's direction. The author reviews the code
before it is public. UI logic and glue code are not reviewed as deeply as the
solver's algorithms.

The add-on's internal algorithms have not been scrutinized as deeply as the
solver engine's academic papers. Keep that in mind for research or production
work. The solver engine itself is backed by the peer-reviewed publications it
ships with.

## Code Quality and Testing

An automated test suite in CI verifies day-to-day behavior through the add-on's
UI flows; see Blender CI under
[GitHub Actions](https://github.com/st-tech/ppf-contact-solver#-github-actions)
in the README. The coding agents help write and maintain these tests. Finding
every edge-case bug is not a hard requirement, so occasional bugs remain.

If you find one,
[open an issue on GitHub](https://github.com/st-tech/ppf-contact-solver/issues);
[Reaching the Author](reaching_the_author.md#reporting-a-bug) lists what to
attach. Reports with a reproduction path help most.
