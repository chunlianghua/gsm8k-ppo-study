"""Project-local veRL v1 agent: reuse its terminal scorer; add sparse training rewards."""

import json
import os
from pathlib import Path

from step_match import token_events
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop


class StepRewardOutput(AgentLoopOutput):
    def as_dict(self):
        field = super().as_dict()  # built-in GSM8K score remains on the terminal token
        info = field["extra_fields"].pop("step_reward_info")
        scores = field["rm_scores"]
        events = info["events"]
        for index, value, _ in events:
            scores[index] += value
        row = {
            "step": info["step"],
            "example": info["example"],
            "final": self.reward_score,
            "response_tokens": len(self.response_ids),
            "events": events,
            "sum": float(scores.sum().item()),
        }
        # Separate tiny audit file per worker; no generated answer text is stored.
        log = Path(os.environ["GSM8K_RUN_DIR"]) / f"events-{os.getpid()}.jsonl"
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return field


class StepRewardAgent(SingleTurnAgentLoop):
    async def run(self, sampling_params, **kwargs):
        output = await super().run(sampling_params, **kwargs)
        info = kwargs["extra_info"]
        if info["split"] != "train":
            return output  # evaluation stays strictly 0/1
        data = output.model_dump(exclude_unset=True)
        data["extra_fields"] = dict(output.extra_fields)
        data["extra_fields"]["step_reward_info"] = {
            "step": int(kwargs["global_steps"]),
            "example": int(info["index"]),
            "events": token_events(
                self.tokenizer,
                output.response_ids,
                output.response_mask,
                info["answer"],
                kwargs["reward_model"]["ground_truth"],
            ),
        }
        return StepRewardOutput(**data)
