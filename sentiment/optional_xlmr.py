"""Optional GPU fine-tuning recipe. Requires transformers, accelerate and sentencepiece."""

import math

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import Corpus
from .metrics import multilabel_metrics, probs_to_labels, tune_thresholds


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This optional recipe requires a GPU.")
    set_seed(42)
    corpus = Corpus()
    name = "FacebookAI/xlm-roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(name)

    def dataset(indices):
        encoded = tokenizer(
            [corpus.text[i] for i in indices], truncation=True, max_length=128
        )
        return [
            dict(**{k: v[j] for k, v in encoded.items()}, labels=corpus.y[i].tolist())
            for j, i in enumerate(indices)
        ]

    y = corpus.y[corpus.train]
    weight = torch.tensor((len(y) - y.sum(0)) / y.sum(0))

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                out.logits, labels.float(), pos_weight=weight.to(labels.device)
            )
            return (loss, out) if return_outputs else loss

    def sigmoid(logits):
        return 1 / (1 + np.exp(-logits))

    def validate(result):
        labels = probs_to_labels(sigmoid(result.predictions), np.full(3, 0.5))
        return {"macro_f1": f1_score(result.label_ids, labels, average="macro")}

    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=3, problem_type="multi_label_classification"
    )
    args = TrainingArguments(
        output_dir="xlmr_checkpoints",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        num_train_epochs=8,
        weight_decay=0.01,
        warmup_steps=int(0.1 * math.ceil(len(y) / 16) * 8),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=True,
        report_to="none",
        seed=42,
    )
    validation = dataset(corpus.val)
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=dataset(corpus.train),
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=validate,
    )
    trainer.train()
    thresholds = tune_thresholds(
        corpus.y[corpus.val], sigmoid(trainer.predict(validation).predictions)
    )
    print(
        multilabel_metrics(
            corpus.y[corpus.test],
            sigmoid(trainer.predict(dataset(corpus.test)).predictions),
            thresholds,
        )[0]
    )


if __name__ == "__main__":
    main()
