"""Reasoning in miniature (lesson A15): add four digits modulo 10, with or without 'thinking out loud'.

    problem   3+4+2+4+1=
    direct    3+4+2+4+1=4            the answer in ONE step: the network must add five numbers in a single forward pass
    thinking  3+4+2+4+1=3+4=2,2+2=4,4+4=3,3+1=4      one small sum per step: the answer is the last digit, and every step is easy

A reward anyone can check: is the last digit of the completion the right one?
"""
import random
import torch
from models.modern.model import ModernGPT
from models.example.tokenizer import MyGptTokenizer
from modules.optim import AdamW
from modules.loss import cross_entropy
from models.rl.common import sample

MOD = 5          # digits 0-4, sums wrap around: 3+4 = 2

def arithmetic_tokenizer() -> MyGptTokenizer:
    """Our usual tokenizer has no digits. Same size (87), different symbols: 0-9, '+', '=', ',', plus <unk> and <EOS>."""
    tok = MyGptTokenizer()
    symbols = list('0123456789+=, ')
    tok.vocabulary = {'<unk>': 0, **{s: i + 1 for i, s in enumerate(symbols)}, '<EOS>': 86}
    return tok

def new_model(seed=0, embed_dim=64, num_layers=2, num_heads=4) -> ModernGPT:
    torch.manual_seed(seed)
    model = ModernGPT(max_seq_length=40, embed_dim=embed_dim, num_layers=num_layers, num_heads=num_heads)
    model.tokenizer = arithmetic_tokenizer()
    return model

def make_problem(rng: random.Random, n_terms: int=5):
    digits = [rng.randrange(MOD) for _ in range(n_terms)]
    return '+'.join(map(str, digits)) + '=', digits

def solution(digits: list, thinking: bool, noise: float=0.0, rng: random.Random=random) -> str:
    """The completion: just the answer, or one small sum per step ('3+4=2,2+2=4,...': every step adds two numbers).
    noise: the chance that a step is written WRONG (and the later steps carry on from the wrong number): a careless teacher."""
    steps, running = [], digits[0]
    for d in digits[1:]:
        new = (running + d) % MOD
        if rng.random() < noise:
            new = rng.randrange(MOD)
        steps.append(f'{running}+{d}={new}')
        running = new
    return ','.join(steps) if thinking else str(running)

def correct_answer(prompt: str) -> int:
    return sum(int(c) for c in prompt[:-1].split('+')) % MOD

def final_digit(text: str):
    """The answer of a completion: its last character, if it is a digit."""
    return int(text[-1]) if text and text[-1].isdigit() else None

def reward(texts: list) -> torch.Tensor:
    """Verifiable reward for FULL texts (prompt + completion): 1 if the last digit is right, else 0."""
    out = []
    for text in texts:
        prompt = text[:text.index('=') + 1]
        out.append(float(final_digit(text) == correct_answer(prompt)))
    return torch.tensor(out)

def sft(model, steps=1000, batch_size=64, thinking=True, lr=1e-3, seed=0, n_terms=5, eval_every=0, noise=0.0, losses: list=None):
    """Imitate worked solutions (supervised): next-token loss on 'problem + solution'. Returns the model; the loss of every step is appended to `losses` if you pass a list."""
    rng = random.Random(seed)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        texts = []
        for _ in range(batch_size):
            prompt, digits = make_problem(rng, n_terms)
            texts.append(prompt + solution(digits, thinking, noise, rng))
        ids, _ = model.tokenizer.tokenize(texts)
        logits = model(ids[:, :-1])
        targets = ids[:, 1:]
        keep = (targets != 0) & (torch.arange(targets.shape[1]) >= n_terms * 2 - 1)        # the loss on the solution only, not on the problem
        loss = cross_entropy(logits[keep], targets[keep])
        opt.zero_grad(); loss.backward(); opt.step()
        if losses is not None:
            losses.append(loss.item())
        if eval_every and (step + 1) % eval_every == 0:
            print(f'step {step + 1}: loss {loss.item():.3f}, accuracy {accuracy(model, n=100):.2f}', flush=True)
    return model

def make_prompts(n, seed, n_terms=5):
    rng = random.Random(seed)
    return [make_problem(rng, n_terms)[0] for _ in range(n)]

def attempts(model, prompts, k=1, temperature=1.0, greedy=False):
    """k completions for every prompt (texts): [[text, ...] for each prompt]."""
    tok = model.tokenizer
    flat = [p for p in prompts for _ in range(k)]
    ids, _ = tok.tokenize(flat, add_eos=False)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=26, eos_token_id=tok.vocabulary["<EOS>"], greedy=greedy, temperature=temperature)
    texts = tok.decode(out.tolist())
    return [texts[i * k:(i + 1) * k] for i in range(len(prompts))]

def accuracy(model, n=300, seed=999, greedy=True, n_terms=5):
    prompts = make_prompts(n, seed, n_terms)
    texts = [t[0] for t in attempts(model, prompts, 1, greedy=greedy)]
    return reward(texts).mean().item()

# ---------- many tries: pass@k and majority vote ----------

def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k tries is right, estimated from n tries of which c were right:
    1 - (ways to pick k tries that are ALL wrong) / (ways to pick any k tries)."""
    from math import comb
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)

def majority_vote(texts: list):
    """The most common final digit among the attempts (the 'self-consistency' answer). None if no attempt had one."""
    from collections import Counter
    votes = Counter(d for d in map(final_digit, texts) if d is not None)
    return votes.most_common(1)[0][0] if votes else None

def many_tries(model, n_problems=100, n=16, ks=(1, 4, 16), seed=999, temperature=1.0):
    """Sample n attempts per problem. Returns average pass@k and majority-vote accuracy over the problems, for every k in ks."""
    prompts = make_prompts(n_problems, seed)
    tries = attempts(model, prompts, n, temperature)
    right = [[float(final_digit(t) == correct_answer(p)) for t in ts] for p, ts in zip(prompts, tries)]
    out = {}
    for k in ks:
        out[f'pass@{k}'] = sum(pass_at_k(n, int(sum(r)), k) for r in right) / n_problems
        out[f'majority@{k}'] = sum(majority_vote(ts[:k]) == correct_answer(p) for p, ts in zip(prompts, tries)) / n_problems
    return out

# ---------- distillation: learn from a teacher's written solutions ----------

def distill(student, teacher, n_problems=3000, steps=600, batch_size=64, lr=1e-3, only_correct=True, seed=0, losses: list=None):
    """The student imitates solutions WRITTEN BY THE TEACHER (sampled, not the true ones). only_correct=True keeps the teacher's
    solutions whose final answer is right (a checker, as in RL); False copies everything, mistakes included."""
    prompts = make_prompts(n_problems, seed + 1000)
    texts = [t for ts in attempts(teacher, prompts, 1, 1.0) for t in ts]
    if only_correct:
        texts = [t for t in texts if reward([t]).item() == 1.0]
    rng = random.Random(seed)
    opt = AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        batch = rng.sample(texts, k=min(batch_size, len(texts)))
        ids, _ = student.tokenizer.tokenize(batch)
        logits, targets = student(ids[:, :-1]), ids[:, 1:]
        keep = (targets != 0) & (torch.arange(targets.shape[1]) >= 9)
        loss = cross_entropy(logits[keep], targets[keep])
        opt.zero_grad(); loss.backward(); opt.step()
        if losses is not None:
            losses.append(loss.item())
    return student

def sampled_accuracy(model, n_problems=200, seed=999):
    """Accuracy of ONE sampled attempt (temperature 1) per problem, which is what RL trains."""
    prompts = make_prompts(n_problems, seed)
    return reward([t for ts in attempts(model, prompts, 1, 1.0) for t in ts]).mean().item()

def grpo(model, steps=100, group_size=8, batch_size=64, lr=3e-4, seed=0):
    """GRPO (lesson A13) with the answer checker as the reward. Returns the history: the mean reward of every step (and its KL)."""
    from models.rl.rl_text import rl_train
    return rl_train(model, reward, steps=steps, batch_size=batch_size, group_size=group_size, lr=lr,
                    prompts=make_prompts(500, seed + 5), seed=seed, max_new_tokens=26, log_every=1)

if __name__ == '__main__':      # the numbers in lesson A15 (about 10 minutes); also saved to reasoning_results.json
    import copy, statistics
    from modules.results import save_results
    runs = []
    for seed in range(3):
        torch.manual_seed(seed); random.seed(seed)
        run = {'seed': seed, 'sft_losses': {}}
        for thinking, steps in ((False, 1000), (False, 4000), (True, 1000)):
            m = new_model(seed); losses = []
            sft(m, steps=steps, thinking=thinking, seed=seed, losses=losses)
            name = f"{'thinking' if thinking else 'direct'} {steps} steps"
            run[name] = accuracy(m); run['sft_losses'][name] = losses
        base = new_model(seed); losses = []
        sft(base, steps=1500, thinking=True, noise=0.15, seed=seed, losses=losses)
        run['sft_losses']['noisy base'] = losses
        run['base greedy'] = accuracy(base)
        run['base tries'] = many_tries(base)
        rl = copy.deepcopy(base)
        history = grpo(rl, seed=seed)
        run['grpo_reward_per_step'] = [h['reward'] for h in history]
        run['after GRPO greedy'] = accuracy(rl)
        run['after GRPO tries'] = many_tries(rl)
        student = new_model(seed + 100); losses = []
        sft(student, steps=1500, thinking=True, noise=0.15, seed=seed + 100, losses=losses)
        run['student before'] = sampled_accuracy(student)
        distill_losses = []
        run['student distilled'] = sampled_accuracy(distill(copy.deepcopy(student), rl, seed=seed, losses=distill_losses))
        run['distill_losses'] = distill_losses
        own = copy.deepcopy(student)
        own_history = grpo(own, seed=seed)
        run['student own GRPO'] = sampled_accuracy(own)
        run['student_grpo_reward_per_step'] = [h['reward'] for h in own_history]
        runs.append(run)
        print(seed, {k: (round(v, 2) if isinstance(v, float) else '...') for k, v in run.items()}, flush=True)
    keys = ['direct 1000 steps', 'direct 4000 steps', 'thinking 1000 steps', 'base greedy', 'after GRPO greedy', 'student before', 'student distilled', 'student own GRPO']
    for key in keys:
        print(f'{key:30s} {statistics.mean(r[key] for r in runs):.2f}')
    for stage in ('base tries', 'after GRPO tries'):
        print(stage, {k: round(statistics.mean(r[stage][k] for r in runs), 2) for k in runs[0][stage]})
    save_results(__file__, runs)
