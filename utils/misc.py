import gc as gc
from utils.logger import CustomLogger
import torch as torch
import torch.nn.functional as F
import spacy

logger = CustomLogger(__name__).logger


def CleanCuda():
    gc.collect()
    torch.cuda.empty_cache()


def GetDevice():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        # print(f'There are {torch.cuda.device_count()} GPU(s) available.')
        #logger.info(f'Device name: {torch.cuda.get_device_name(0)}')
    else:
        logger.info('No GPU available, using the CPU instead.')
        device = torch.device("cpu")
    return device


def set_requires_grad(model, requires_grad=True):
    """Set requires_grad for all parameters in the model."""
    for param in model.parameters():
        param.requires_grad = requires_grad


def generate_from_logits(logits,
                         generation_config,
                         max_length=50):
    """
    Generates a sequence of tokens from logits using sampling methods,
    with parameters from the model's generation config.

    Args:
        logits (torch.Tensor): Tensor of shape (batch_size, sequence_length, vocab_size).
        generation_config (object): Model's generation configuration containing parameters like temperature, top_k, top_p.
        max_length (int): The maximum length of the generated sequence.

    Returns:
        generated_sequence (torch.Tensor): The generated sequence of tokens.
    """

    # Extract parameters from the generation config
    temperature = generation_config.temperature if hasattr(generation_config, 'temperature') else 1.0
    top_k = generation_config.top_k if hasattr(generation_config, 'top_k') else None
    top_p = generation_config.top_p if hasattr(generation_config, 'top_p') else None

    # Ensure logits are in the right shape: [batch_size, seq_len, vocab_size]
    batch_size, seq_len, vocab_size = logits.shape

    # Initialize the generated sequence with the last token (or with the first token if you start fresh)
    generated_sequence = torch.zeros(batch_size, 1, dtype=torch.long, device=logits.device)

    for _ in range(max_length):
        # Get the logits for the last token generated
        current_logits = logits[:, -1, :]

        # Apply temperature
        if temperature != 1.0:
            current_logits = current_logits / temperature

        # Apply top-k sampling if specified
        if top_k is not None and top_k > 0:
            values, indices = torch.topk(current_logits, top_k, dim=-1)
            current_logits = torch.full_like(current_logits, float('-inf'))
            current_logits.scatter_(1, indices, values)

        # Apply top-p (nucleus) sampling if specified
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(current_logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = 0

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            current_logits.scatter_(1, indices_to_remove, float('-inf'))

        # Convert logits to probabilities
        probs = F.softmax(current_logits, dim=-1)

        # Sample from the distribution
        next_token = torch.multinomial(probs, 1)

        # Add the sampled token to the generated sequence
        generated_sequence = torch.cat((generated_sequence, next_token), dim=1)

        # Update logits for the next step (we need to get the logits for the new token)
        next_token_logits = torch.zeros(batch_size, 1, vocab_size,
                                        device=logits.device)  # Shape: [batch_size, 1, vocab_size]

        # Get the logits for the next token (here we just use the same logits but should normally use a model to generate the next token logits)
        next_token_logits[:, 0, next_token.squeeze(-1)] = 1  # Set the probability of the next token to 1

        # Concatenate the next token's logits to the existing logits
        logits = torch.cat((logits, next_token_logits), dim=1)

    return generated_sequence.squeeze()


def parse_syntax_tree(root: spacy.tokens.token):
    """

    """
    print(root)
    return

