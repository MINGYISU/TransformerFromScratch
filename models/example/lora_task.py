"""A job for LoRA (lesson I20): the model knows 20 fruits; teach it 10 new ones, using only letters it already knows."""
import random
import torch
from modules.loss import cross_entropy
from modules.optim import AdamW
from modules.lora import trainable_parameters
from models.example.train import FRUITS

NEW_FRUITS = ['apricot', 'avocado', 'blueberry', 'cranberry', 'mulberry', 'nectarine', 'persimmon', 'pineapple', 'raspberry', 'tangerine']
NEW_PROMPTS = {fruit: fruit[:3] for fruit in NEW_FRUITS}        # 'apr' -> apricot  (3 letters, so they differ from the old fruits)

def finetune(model, words, steps: int=300, batch_size: int=8, lr: float=3e-3, seed: int=0):
    """Plain next-token training on `words`. Only parameters with requires_grad=True are updated. Returns the loss of every step."""
    rng = random.Random(seed)
    losses = []
    opt = AdamW(trainable_parameters(model), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        ids, _ = model.tokenizer.tokenize(rng.choices(words, k=batch_size))
        logits = model(ids[:, :-1])
        loss = cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

def knows_new(model) -> float:
    """Fraction of the 10 new fruits written exactly right from their first 3 letters (greedy)."""
    tok = model.tokenizer
    ids, _ = tok.tokenize(list(NEW_PROMPTS.values()), add_eos=False)
    with torch.no_grad():
        out = tok.decode(model.generate(ids, max_new_tokens=14, eos_token_id=tok.vocabulary['<EOS>'], greedy=True).tolist())
    return sum(word == fruit for word, fruit in zip(out, NEW_PROMPTS)) / len(NEW_FRUITS)

def old_loss(model) -> float:
    """Average next-letter loss on the 20 OLD fruit names. It was 0.15 before fine-tuning; a big jump means it forgot them."""
    ids, _ = model.tokenizer.tokenize(FRUITS)
    with torch.no_grad():
        logits = model(ids[:, :-1])
        return cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), ignore_index=0).item()

if __name__ == '__main__':      # the numbers in lesson I20 (about 1 minute); also saved to lora_task_results.json
    import copy, statistics
    from models.example.train import train
    from modules.lora import apply_lora, count_parameters
    from modules.results import save_results
    saved = {}
    for title, words in [('only the new words', NEW_FRUITS), ('new words mixed with the old ones', NEW_FRUITS + FRUITS)]:
        print(title)
        results = {}
        for seed in range(3):
            torch.manual_seed(seed); random.seed(seed)
            base = train(steps=600, save_dir=None, verbose=False, seed=seed)
            for name, rank in [('full fine-tuning', None), ('LoRA r=1', 1), ('LoRA r=2', 2), ('LoRA r=4', 4), ('LoRA r=8', 8)]:
                model = copy.deepcopy(base)
                if rank:
                    apply_lora(model, r=rank)
                losses = finetune(model, words, steps=300, lr=3e-3 if rank else 1e-3)
                results.setdefault(name, []).append({'seed': seed, 'new fruits right': knows_new(model), 'loss on old fruits': old_loss(model),
                                                     'trainable parameters': count_parameters(model)[0], 'losses': losses})
        saved[title] = results
        for name, runs in results.items():
            print(f"  {name:17} trainable {runs[0]['trainable parameters']:6d}   new fruits right {statistics.mean(r['new fruits right'] for r in runs):.2f}   loss on old fruits {statistics.mean(r['loss on old fruits'] for r in runs):.2f}")
    save_results(__file__, saved)
