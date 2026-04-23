import torch
import torch.nn as nn


class Actor(nn.Module):
    """Policy network for discrete LunarLander actions."""

    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.action_dim = action_dim
        # TODO: Build the policy network
        # Hint: This module should transform a state vector into one score per action.
        self.nn = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def evaluate_actions(self, state, action):
        """Return chosen-action log probs and policy entropy."""
        #TODO Fill your code
        logits = self.nn(state)
        # TODO: Convert the raw outputs into log-probabilities
        # Hint: The loss is written in terms of log probabilities rather than plain probabilities.
        log_action_probs = torch.log_softmax(logits, dim=-1)
        # Hint: You will need these when measuring how uncertain the policy is.
        action_probs = torch.softmax(logits, dim=-1)
        # TODO: Mark which action was selected at each step
        # Hint: The provided `action` tensor contains indices, but you need a representation
        # that can isolate one action per row from the full action distribution.
        action_oh = torch.nn.functional.one_hot(action.long(), num_classes=self.action_dim).float()

        # TODO: Extract the log-probability of each chosen action
        # Hint: Use the selected-action mask together with the full table of log probabilities.
        chosen_log_probs = (log_action_probs * action_oh).sum(dim=-1)

        # TODO: Compute the entropy of the action distribution
        # Hint: Entropy should be larger when the policy is spread out and smaller when it is confident.
        entropy = -(action_probs * log_action_probs).sum(dim=-1).mean()

        return chosen_log_probs, entropy
    
    def get_action(self, state, deterministic=False):
        # TODO: Run the policy on a single state
        logits = self.nn(state)

        # TODO: Return a greedy action when deterministic evaluation is requested
        if deterministic:
            return torch.argmax(logits, dim=-1).item()

        action_dist = torch.distributions.Categorical(logits=logits)

        # TODO: Sample and return one action
        return action_dist.sample().item()

