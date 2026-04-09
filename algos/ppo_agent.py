import statistics

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.data.sampler import BatchSampler, SequentialSampler

from drone_nav_rl.algos.ppo_net import ActorCriticRNN


class PPOAgentDiscreteRNN:
    def __init__(self, args):
        self.batch_size = args.batch_size
        self.mini_batch_size = args.mini_batch_size
        self.max_train_steps = args.max_train_steps
        self.lr = args.lr
        self.gamma = args.gamma
        self.lamda = args.lamda
        self.epsilon = args.epsilon
        self.K_epochs = args.K_epochs
        self.entropy_coef = args.entropy_coef
        self.set_adam_eps = args.set_adam_eps
        self.use_grad_clip = args.use_grad_clip
        self.use_lr_decay = args.use_lr_decay
        self.device = args.device

        self.ac = ActorCriticRNN(args).to(self.device)
        if self.set_adam_eps:
            self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=self.lr, eps=1e-5)
        else:
            self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=self.lr)

    def reset_rnn_hidden(self):
        self.ac.actor_rnn_hidden = None
        self.ac.critic_rnn_hidden = None

    def choose_action(self, s, evaluate=False):
        s_tensor = torch.tensor(s, dtype=torch.float, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logit = self.ac.actor(s_tensor)
            dist = Categorical(logits=logit)
            if evaluate:
                return torch.argmax(logit, dim=-1).item(), None
            a = dist.sample()
            return a.item(), dist.log_prob(a).item()

    def get_value(self, s):
        s_tensor = torch.tensor(s, dtype=torch.float, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.ac.critic(s_tensor).item()

    def train(self, replay_buffer, total_steps):
        batch = replay_buffer.get_training_data()
        for k in ["s", "a", "a_logprob", "adv", "v_target", "active"]:
            dtype = torch.float if k in ["s", "a_logprob", "adv", "v_target"] else torch.long
            batch[k] = torch.as_tensor(batch[k], device=self.device, dtype=dtype)

        metrics = {
            "loss/policy_loss": [],
            "loss/value_loss": [],
            "loss/entropy": [],
            "loss/clip_fraction": [],
            "loss/approx_kl": [],
        }

        for _epoch in range(self.K_epochs):
            for idx in BatchSampler(SequentialSampler(range(self.batch_size)), self.mini_batch_size, False):
                self.reset_rnn_hidden()

                s_batch = batch["s"][idx]
                logits = self.ac.actor(s_batch)
                values = self.ac.critic(s_batch).squeeze(-1)

                dist = Categorical(logits=logits)
                entropy = dist.entropy().mean()

                logprobs_new = dist.log_prob(batch["a"][idx])
                logprobs_old = batch["a_logprob"][idx]
                ratios = torch.exp(logprobs_new - logprobs_old)

                surr1 = ratios * batch["adv"][idx]
                surr2 = torch.clamp(ratios, 1 - self.epsilon, 1 + self.epsilon) * batch["adv"][idx]
                policy_loss_per_step = -torch.min(surr1, surr2)

                active_mask = batch["active"][idx].float()
                policy_loss = (policy_loss_per_step * active_mask).sum() / active_mask.sum()

                value_loss_per_step = (values - batch["v_target"][idx]) ** 2
                value_loss = (value_loss_per_step * active_mask).sum() / active_mask.sum()

                with torch.no_grad():
                    clip_frac = ((ratios > 1 + self.epsilon) | (ratios < 1 - self.epsilon)).float()
                    clip_fraction = (clip_frac * active_mask).sum() / active_mask.sum()

                    approx_kl = logprobs_old - logprobs_new
                    approx_kl = (approx_kl * active_mask).sum() / active_mask.sum()

                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                if self.use_grad_clip:
                    nn.utils.clip_grad_norm_(self.ac.parameters(), 0.5)
                self.optimizer.step()

                metrics["loss/policy_loss"].append(policy_loss.item())
                metrics["loss/value_loss"].append(value_loss.item())
                metrics["loss/entropy"].append(entropy.item())
                metrics["loss/clip_fraction"].append(clip_fraction.item())
                metrics["loss/approx_kl"].append(approx_kl.item())

        if self.use_lr_decay:
            self.lr_decay(total_steps)

        return {k: statistics.mean(v_list) if v_list else 0.0 for k, v_list in metrics.items()}

    def lr_decay(self, total_steps):
        lr_now = 0.9 * self.lr * (1 - total_steps / self.max_train_steps) + 0.1 * self.lr
        for g in self.optimizer.param_groups:
            g["lr"] = lr_now
