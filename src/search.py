"""Select a learning rate, test targeted variations, and repeat the winner."""


def staged_search(config, rate_key, rates, fit, validation_value, *, maximize):
    """Call fit with a trial name, seed, and resolved configuration."""
    selection_seed = config.get("selection_seed", config["seeds"][0])

    def score(trial):
        return validation_value(trial[2]) * (-1 if maximize else 1)

    trials = []
    for rate in rates:
        name, settings = f"lr-{rate:g}", {**config, rate_key: rate}
        trials.append((name, settings, fit(name, selection_seed, settings)))
    _, best_rate_settings, _ = min(trials, key=score)

    for name, overrides in config.get("search_followups", {}).items():
        settings = dict(best_rate_settings)
        for field, value in overrides.items():
            settings[field] = {**settings[field], **value} if isinstance(value, dict) else value
        trials.append((name, settings, fit(name, selection_seed, settings)))

    winner, settings, result = min(trials, key=score)
    selected = [result]
    for seed in config["seeds"]:
        if seed != selection_seed:
            selected.append(fit(winner, seed, settings))
    return {"winner": winner, "search": [trial[2] for trial in trials], "selected": selected}
