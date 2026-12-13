"""BERT-only compatibility port of the upstream architecture helpers.

Layer inputs are built explicitly to support Transformers 4.57 keyword args.
It also avoids upstream's encoder.layers/encoder.layer typo and CUDA literals.
"""
import torch


def get_backbone(model):
    return getattr(model, model.base_model_prefix)


def get_encoder(model):
    return get_backbone(model).encoder


def get_layers(model):
    return get_encoder(model).layer


def get_mha_proj(model, index):
    return get_layers(model)[index].attention.output


def get_ffn1(model, index):
    return get_layers(model)[index].intermediate


def get_ffn2(model, index):
    return get_layers(model)[index].output


def get_classifier(model):
    return model.classifier


@torch.no_grad()
def remove_padding(hidden_states, attention_mask):
    return hidden_states.reshape(-1, hidden_states.shape[-1])[attention_mask.reshape(-1).bool()]


def register_mask(module, mask):
    def hook(_, inputs):
        return (inputs[0] * mask, *inputs[1:])
    return module.register_forward_pre_hook(hook)


def apply_neuron_mask(model, neuron_mask):
    return [register_mask(get_ffn2(model, i), neuron_mask[i]) for i in range(len(neuron_mask))]


class MaskNeurons:
    def __init__(self, model, neuron_mask):
        self.handles = apply_neuron_mask(model, neuron_mask)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()


def hijack_input(module, list_to_append):
    return module.register_forward_pre_hook(lambda _, inputs: list_to_append.append(inputs))


@torch.no_grad()
def collect_layer_inputs(model, head_mask, neuron_mask, layer_idx, prev_inputs):
    if model.config.model_type not in {"bert", "roberta"}:
        raise ValueError("This compatibility adapter supports BERT only.")
    device = next(model.parameters()).device
    if layer_idx == 0:
        backbone = get_backbone(model)
        result = []
        for raw in prev_inputs:
            batch = {key: value.to(device) for key, value in raw.items()}
            inputs = batch["input_ids"]
            types = batch.get("token_type_ids", torch.zeros_like(inputs))
            hidden = backbone.embeddings(input_ids=inputs, token_type_ids=types)
            attention = batch.get("attention_mask", torch.ones_like(inputs))
            extended = backbone.get_extended_attention_mask(attention, inputs.shape)
            result.append([hidden, extended, head_mask[0].view(1, -1, 1, 1)])
        return result
    previous_layer = get_layers(model)[layer_idx - 1]
    result = []
    for batch in prev_inputs:
        with MaskNeurons(model, neuron_mask):
            output = previous_layer(
                hidden_states=batch[0], attention_mask=batch[1],
                head_mask=head_mask[layer_idx - 1].view(1, -1, 1, 1),
            )
        result.append([output[0], batch[1], head_mask[layer_idx].view(1, -1, 1, 1)])
    return result
