"""AMOR prompts, completion masking, and strict generation parsing."""
import json

from src.data import LABELS, PRIMARY

# Short Spanish definitions for the AMOR categories, in the fixed corpus order.
DEFINITIONS = {
    "care/attention": "Cuidar, proteger o causar daño y sufrimiento a otros.",
    "equality/equity": "Dar un trato igualitario y evitar la discriminación y los privilegios injustos.",
    "Proportionality": "Asignar recompensas o consecuencias en proporción a la contribución o la conducta.",
    "Loyalty": "Mantener la lealtad, la solidaridad y los compromisos con el grupo.",
    "Authority": "Respetar o desafiar la autoridad, las jerarquías y las obligaciones de un rol.",
    "Purity": "Preservar la pureza o lo sagrado y evitar lo percibido como degradante o contaminante.",
    "Freedom": "Defender la autonomía y la capacidad de decidir frente a la coacción.",
    "Honor": "Proteger o dañar la dignidad, el honor y la reputación.",
    "Property": "Respetar la propiedad y la posesión, incluidas las infracciones como el robo.",
    "none": "Ausencia de contenido moral identificable.",
}
TASK_INSTRUCTIONS = {
    "score": (
        'Estima el apoyo de los anotadores ajustado por su confianza para cada categoría. '
        'Cada puntuación es independiente, está entre 0 y 1 y la suma es libre. '
        'Devuelve únicamente un objeto JSON con la clave "scores" y diez números, '
        'en el orden de las categorías y con tres cifras decimales.'
    ),
    "label": (
        'Predice la categoría principal asignada por los anotadores. '
        'Devuelve únicamente un identificador exacto de la lista, respetando las mayúsculas.'
    ),
}
SYSTEM = ("Analiza el contenido moral del comentario en español. Usa estas categorías, en este orden.\n"
          + "\n".join(f"{label}: {DEFINITIONS[label]}" for label in LABELS))
PROMPT_REVISION = 1


def messages(text, task):
    quoted = json.dumps(text, ensure_ascii=False).replace("<|", "\\u003c|")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{TASK_INSTRUCTIONS[task]}\nComentario (cadena JSON): {quoted}"}]


def chat_ids(tokenizer, chat, generation=False):
    return tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=generation, return_dict=True)["input_ids"]


def prompt_for(tokenizer, text, task, config):
    budget = config["max_length"] - config["generation_tokens"][task]
    original = chat_ids(tokenizer, messages(text, task), generation=True)
    if len(original) <= budget:
        return text, original, len(original)

    # Find a fitting prefix of the original comment. Instructions and delimiters stay fixed.
    low, high = 0, len(text) - 1
    best_ids = chat_ids(tokenizer, messages("", task), generation=True)
    if len(best_ids) > budget:
        raise ValueError(f"The {task} prompt template exceeds its configured token budget")
    while low < high:
        length = (low + high + 1) // 2
        ids = chat_ids(tokenizer, messages(text[:length], task), generation=True)
        if len(ids) <= budget:
            low, best_ids = length, ids
        else:
            high = length - 1
    return text[:low], best_ids, len(original)


def training_example(tokenizer, visible_text, task, prompt_ids, row, config):
    if task == "score":
        answer = '{"scores":[' + ",".join(f"{score:.3f}" for score in row[PRIMARY]) + "]}"
    else:
        answer = row["gold_label"]
        if answer not in LABELS:
            raise ValueError("Gold-label SFT requires a resolved gold label")
    full = chat_ids(tokenizer, [*messages(visible_text, task), {"role": "assistant", "content": answer}])
    if full[:len(prompt_ids)] != prompt_ids:
        raise ValueError("The chat template renders different training and generation prompts")
    completion = full[len(prompt_ids):]
    try:
        end = completion.index(tokenizer.eos_token_id)
    except ValueError as exc:
        raise ValueError("The chat template omitted the end-of-answer token") from exc
    completion = completion[:end + 1]
    if end == 0 or len(completion) > config["generation_tokens"][task]:
        raise ValueError(f"The {task} reference exceeds its reserved completion budget or is empty")
    return {"input_ids": prompt_ids + completion,
            "completion_mask": [0] * len(prompt_ids) + [1] * len(completion)}


def parse_prediction(text, task):
    text = text.strip()
    if task == "label":
        return LABELS.index(text) if text in LABELS else None

    # Using the root object's pairs leaves duplicate or extra keys visible.
    try:
        pairs = json.loads(text, object_pairs_hook=tuple)
    except (ValueError, RecursionError):
        return None
    if not isinstance(pairs, tuple) or len(pairs) != 1 or pairs[0][0] != "scores":
        return None
    scores = pairs[0][1]
    if (not isinstance(scores, list) or len(scores) != len(LABELS)
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in scores)):
        return None
    return scores
