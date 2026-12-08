"""Independent fixed-budget evaluations of a frozen policy."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EvaluationConfig:
    interval: int = 9  # nine training updates, then one evaluation
    slots: int = 1
    steps: int = 256
    seed: int = 987654

    def __post_init__(self):
        for key in ("interval","slots","steps","seed"):
            val=getattr(self,key)
            if type(val) is not int or val < 0:
                raise ValueError(f"Invalid evaluation {key}")
        if self.slots < 1 or self.steps < 1 or self.seed+self.slots-1 > 0xffffffff:
            raise ValueError("Invalid evaluation slots, steps or seed")


def summarize(session, update, config):
    """Observed episode lengths include right-censored episodes at the budget."""
    episodes=list(session.episode_history)
    lengths=[e["seconds"] for e in episodes]
    unfinished=[r for r in session.records if r["episode_steps"]>0]
    lengths.extend(r["episode_game_seconds"] for r in unfinished)
    if not lengths:
        raise ValueError("Evaluation returned no episodes")
    score=sum(lengths)/len(lengths)
    if not math.isfinite(score):
        raise ValueError("Invalid evaluation score")
    return dict(update=update, seed=config.seed, slots=config.slots,
                steps_per_slot=config.steps, transitions=session.total_steps,
                mean_observed_survival_seconds=score, max_observed_survival_seconds=max(lengths),
                completed=sum(r["episodes"] for r in session.records), censored=len(unfinished),
                crashes=sum(r["crashes"] for r in session.records),
                total_reward=sum(r["total_reward"] for r in session.records),
                game_seconds=session.game_seconds)


def better(candidate, previous):
    if previous is None:
        return True
    # Compare only matching evaluation protocols.
    if any(candidate[k]!=previous[k] for k in ("seed","slots","steps_per_slot")):
        return True
    return (candidate["mean_observed_survival_seconds"],-candidate["crashes"],candidate["total_reward"]) > (
            previous["mean_observed_survival_seconds"],-previous["crashes"],previous["total_reward"])
