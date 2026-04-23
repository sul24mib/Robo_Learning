import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal, TanhTransform, TransformedDistribution
from helpers.utils import build_hidden_layer


class ActorCritic(nn.Module):
    def __init__(
        self,
        state_size,
        action_size,
        shared_layers,
        critic_hidden_layers=None,
        actor_hidden_layers=None,
        seed=0,
        init_type=None,
    ):
        """
        Neural network that outputs both the policy (actor) and value (critic) estimates.

        Args:
            state_size (tuple): Height and width of the processed image
            action_size (int): Dimensionality of the action space
            shared_layers (list): List of shared layer sizes
            critic_hidden_layers (list): List of critic hidden layer sizes
            actor_hidden_layers (list): List of actor hidden layer sizes
            seed (int): Random seed
            init_type (str): Weight initialization type
        """
        super(ActorCritic, self).__init__()
        self.init_type = init_type
        torch.manual_seed(seed)

        # TODO: Create a learnable parameter that controls policy exploration
        # Hint: The actor predicts the center of a continuous action distribution,
        # but the policy also needs a learned spread term for each action dimension.
        # Initialize log_std around -0.5 (smaller initial exploration)
        self.sigma = nn.Parameter(torch.full((action_size,), -1.0))

        critic_hidden_layers = critic_hidden_layers or []
        actor_hidden_layers = actor_hidden_layers or []

        # The observations in this environment are images, so the network should
        # begin with a convolutional encoder rather than a simple MLP.
        # TODO: Build the convolutional encoder used for image observations
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        # TODO: Compute the flattened feature size after the encoder/pooling stage
        linear_input_size = 64


        # Hint: This shared block should sit between the CNN encoder and the
        # actor/critic-specific heads.
        self.shared_layers = build_hidden_layer(linear_input_size, shared_layers)

        # Critic network
        # TODO: Build the critic branch
        if critic_hidden_layers:
            self.critic_hidden = build_hidden_layer(shared_layers[-1], critic_hidden_layers)
            self.critic = nn.Linear(critic_hidden_layers[-1], 1)
        else:
            self.critic_hidden = None
            self.critic = nn.Linear(shared_layers[-1], 1)

        # Actor network
        # TODO: Build the actor branch
        if actor_hidden_layers:
            self.actor_hidden = build_hidden_layer(shared_layers[-1], actor_hidden_layers)
            self.actor = nn.Linear(actor_hidden_layers[-1], action_size)
        else:
            self.actor_hidden = None
            self.actor = nn.Linear(shared_layers[-1], action_size)

        if self.init_type is not None:
            self.shared_layers.apply(self._initialize)
            self.critic.apply(self._initialize)
            self.actor.apply(self._initialize)
            if self.critic_hidden is not None:
                self.critic_hidden.apply(self._initialize)
            if self.actor_hidden is not None:
                self.actor_hidden.apply(self._initialize)

    def _initialize(self, n):
        if isinstance(n, nn.Linear):
            if self.init_type == "xavier-uniform":
                nn.init.xavier_uniform_(n.weight.data)
            elif self.init_type == "xavier-normal":
                nn.init.xavier_normal_(n.weight.data)
            elif self.init_type == "kaiming-uniform":
                nn.init.kaiming_uniform_(n.weight.data)
            elif self.init_type == "kaiming-normal":
                nn.init.kaiming_normal_(n.weight.data)
            elif self.init_type == "orthogonal":
                nn.init.orthogonal_(n.weight.data)
            elif self.init_type == "uniform":
                nn.init.uniform_(n.weight.data)
            elif self.init_type == "normal":
                nn.init.normal_(n.weight.data)
            else:
                raise KeyError("initialization type not found")

    def forward(self, state):
        """
        Forward pass mapping state -> (action_loc, value).

        Args:
            state (torch.Tensor): Input state tensor

        Returns:
            tuple: (action_loc, value)
        """

        # TODO: Encode the image input into shared features
        # Hint: Pass the state through the convolutional encoder, pool the spatial
        # features, flatten the result, and then run it through the shared MLP.
        x = self.encoder(state)
        # Adaptive pool to fixed 7x7 then flatten (handles different input sizes)
        x = self.spatial_pool(x)
        x = x.view(x.size(0), -1)
        for layer in self.shared_layers:
            x = F.relu(layer(x))

        # Critic branch
        # TODO: Produce the state-value estimate from the shared features
        # Hint: Optionally apply critic-specific hidden layers before the final value head.
        v = x
        if self.critic_hidden is not None:
            for layer in self.critic_hidden:
                v = F.relu(layer(v))
        value = self.critic(v)

        # Actor branch
        # TODO: Produce the policy location output from the shared features
        a = x
        if self.actor_hidden is not None:
            for layer in self.actor_hidden:
                a = F.relu(layer(a))
        action_loc = self.actor(a)

        # Clamp outputs to prevent NaN from propagating
        action_loc = torch.clamp(action_loc, -10.0, 10.0)
        return action_loc, value

    def get_action_distribution(self, action_loc):
        """Build a tanh-squashed Gaussian policy over bounded actions."""
        # TODO: Convert the learnable exploration parameter into a valid standard deviation
        sigma = F.softplus(self.sigma)

        # TODO: Build the bounded continuous action distribution
        # Hint: The current setup uses a Gaussian base distribution together with a squashing transform.
        # Replace any NaN values with 0 to prevent crash
        action_loc = torch.where(torch.isnan(action_loc), torch.zeros_like(action_loc), action_loc)
        sigma = torch.where(torch.isnan(sigma), torch.ones_like(sigma), sigma)
        base_dist = Independent(Normal(action_loc, sigma), 1)
        transformed_dist = TransformedDistribution(base_dist, [TanhTransform()])
        # Store base_dist for entropy computation since TransformedDistribution
        # does not support .entropy()
        transformed_dist.base_entropy = base_dist.entropy()
        return transformed_dist
