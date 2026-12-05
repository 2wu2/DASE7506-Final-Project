# Agent implementation and scope

The bounded LLM/tool controller in experiment/agent.py accepts only the initial model, notice and model responses. It chooses repair after a compilation error, asks the user for clarification, abstains after two failed attempts, or invokes the LP solver and independent trajectory checker before proposing a plan. It is a minimal workflow agent, not an autonomous multi-agent system. The policy is deterministic; semantic extraction uses the frozen LLM.

Run `python -m experiment.agent` to replay the archived responses. This consumes zero new LLM calls. Its 240 inputs are the previously inspected transfer set, not a new held-out experiment. Correct updates remain 218/240 (110 canonical,108 rewritten): orchestration does not improve semantic accuracy. There are 217 plan proposals,20 clarification requests and3 abstentions. A plan feasible for a wrongly updated model can still be wrong for the real notice. No automatic deployment is performed.

Tests cover repair routing, clarification without solving, and bounded failure. The complete suite has82 passing tests. Full online agent generation and fresh blind evaluation remain future work; do not present this replay as a new GPU experiment or independent agent gain.
