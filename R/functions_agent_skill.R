# agent skill ------------------------------------------------------------------

#' Install the bixverse.gpu agent skill
#'
#' @description
#' bixverse.gpu ships a skill that teaches coding agents how to *use* the
#' package: which GPU function replaces which bixverse step, the knobs that
#' differ, what does not run on the GPU and the traps. This copies it out of
#' the installed package to where your agent looks for it. It complements the
#' bixverse skill, see [bixverse::install_agent_skill()].
#'
#' The skill is versioned with the package, so re-run this after upgrading
#' bixverse.gpu to keep the agent in sync with the code.
#'
#' @details
#' `SKILL.md` follows the Agent Skills open standard, so the same files serve
#' every agent; only the directory differs. `"claude"` installs to
#' `.claude/skills`, `"codex"` to `.agents/skills`, which Codex and other agents
#' scan. Run a project install from the project root.
#'
#' @param dest String or `NULL`. Skills directory to install into; the skill
#' lands in a `bixverse-gpu` subdirectory. Overrides `agent` and `scope`.
#' @param agent String. One of `c("claude", "codex")`.
#' @param scope String. One of `c("user", "project")`: under the home
#' directory, or under the working directory.
#' @param overwrite Boolean. Replace an existing installation. Defaults to
#' `FALSE`, in which case an existing `bixverse-gpu` directory causes an error
#' rather than a silent clobber.
#'
#' @returns The path the skill was written to, invisibly.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Claude Code, into ~/.claude/skills
#' install_agent_skill_gpu()
#'
#' # Codex and other open standard agents, into ./.agents/skills
#' install_agent_skill_gpu(agent = "codex", scope = "project")
#'
#' # refresh after a package upgrade
#' install_agent_skill_gpu(overwrite = TRUE)
#' }
install_agent_skill_gpu <- function(
  dest = NULL,
  agent = c("claude", "codex"),
  scope = c("user", "project"),
  overwrite = FALSE
) {
  agent <- match.arg(agent)
  scope <- match.arg(scope)

  # checks
  checkmate::qassert(dest, c("S1", "0"))
  checkmate::assertChoice(agent, c("claude", "codex"))
  checkmate::assertChoice(scope, c("user", "project"))
  checkmate::qassert(overwrite, "B1")

  source_dir <- system.file("skills", "bixverse-gpu", package = "bixverse.gpu")
  if (source_dir == "") {
    stop(paste(
      "The agent skill was not found in the installed package. This usually",
      "means bixverse.gpu was installed from a source tree predating the skill."
    ))
  }

  dest <- path.expand(
    if (is.null(dest)) bixverse:::.agent_skill_dir(agent, scope) else dest
  )
  target <- file.path(dest, "bixverse-gpu")

  if (dir.exists(target) || bixverse:::.is_symlink(target)) {
    if (!overwrite) {
      stop(sprintf(
        "A bixverse-gpu skill already exists at %s. Re-run with `overwrite = TRUE`.",
        target
      ))
    }
    unlink(target, recursive = TRUE, force = TRUE)
  }

  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  # copies source_dir itself (not just its contents), giving dest/bixverse-gpu
  ok <- file.copy(source_dir, dest, recursive = TRUE)
  if (!ok || !file.exists(file.path(target, "SKILL.md"))) {
    stop(sprintf("Failed to install the agent skill to %s", target))
  }

  message(sprintf("bixverse.gpu agent skill installed to %s", target))
  message("Start a new agent session to pick it up.")

  invisible(target)
}
