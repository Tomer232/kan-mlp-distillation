# Project council

Read this file first. Tomer requires three independent reviews for every new project mission or idea. The council advises. Tomer makes the final decision.

| Reviewer | Required effort |
| --- | --- |
| GPT-6.3 Astra | high |
| Claude Opus 5.5 | high |
| Claude Fable 5.2 | high |

## Who convenes the council

Only the top-level agent handling Tomer's request convenes the council. **If you are a delegated reviewer or implementer, do not delegate or convene another council.** Stay within the brief. If a material new decision arises, pause the affected work and report it to the parent.

## When to review

- Review every new task, idea or approach from Tomer or an agent, including proposals, protocol decisions, experiment launches and material changes to approved scope. A run whose results will be reported or used to choose a configuration is an experiment. When in doubt, review.
- Read-only scoping may precede the votes. Get the decision before making edits, committing, acting on a VM or starting runs. One review covers the commands, tests and routine fixes within its approved brief. Plain factual questions need no vote unless they introduce a proposal.
- Honor stop requests immediately. If immediate action is necessary to prevent harm, take only the minimum authorized protective action and report it promptly.

## How to review

1. Give all three reviewers the same brief, including Tomer's words verbatim with secrets redacted, context, constraints, alternatives, scope, exclusions and acceptance checks. Each considers the options independently. Record your own assessment before reading peer votes. Do not share other votes in the first round.
2. Count yourself once only if your actual model and effort match a seat. Request the remaining seats through T3 `delegate_task` with the exact models and high effort (`reasoningEffort` for Codex, `effort` for Claude). Verify which models ran. Use read-only reviewers. Include these instructions in the brief if a checkout lacks them.
3. Each reviewer states **APPROVE** or **PUSH BACK**, gives a reason, discloses authorship and names any required fix. Keep conditional approvals open until confirmed. Show Tomer each named verdict, disagreements, proposed resolution and outstanding risks.
4. Resolve objections and submit the revised brief for confirmation. A material change goes back to all three. After two unresolved revision rounds, pause and present the remaining choices to Tomer. If a seat is missing, unavailable or mismatched, disclose it and pause. Only Tomer may authorize a substitution, waiver or override.
5. **Full green means three explicit approvals of the same final scope.** Silence, a majority and an override do not count as unanimity. Keep proposal approval separate from verification of completed work. When sign-off is requested, have all three review the outcome and test evidence before declaring it verified. Record approved protocol changes and their rationale in the protocol changelog.

Use this file as the single source of the rule. Preserve the project instructions in `README.md` and the experimental safeguards in `docs/protocol.md`.
