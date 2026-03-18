# Copyright 2023 Cheng Li
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
from enum import Enum
from functools import total_ordering
from pprint import pformat
from typing import Union

import fire

from llm_analysis.config import (DtypeConfig, GPUConfig, ModelConfig,
                                 ParallelismConfig, get_dtype_config_by_name,
                                 get_gpu_config_by_name,
                                 get_model_config_by_name)
from llm_analysis.constant import *
from llm_analysis.logger import logger
from llm_analysis.utils import _latency_to_string, _num_to_string, within_range


@total_ordering
class ActivationRecomputation(Enum):
    NONE = 0
    """No activation recomputation; requires the most amount of memory."""
    ATTN_COMPUTE = 1
    """Selectively checkpoints the attention computation (QK^T matrix multiply, softmax, softmax dropout, and attention over
    V.) in the attention module of a transformer layer;
    this part takes up a considerable amount of memory but are not computationally expensive to
    recompute"""
    ATTN = 2
    """Selectively checkpoints the input to the attention module in a transformer layer; requires an extra forward pass on attention."""
    NORM_ATTN_NORM = 3
    """Selectively checkpoints the input to the sequence of modules (layernom-attention-layernom) in a transformer layer; requires an extra forward pass on (layernom-attention-layernom)."""
    FULL = 4
    """Full activation recomputation stores the input to the transformer layer; requires the least
    amount of memory; requires an extra forward pass of the layer."""

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            return self.value < other.value
        return NotImplemented


@total_ordering
class DSZeRO(Enum):
    NONE = 0
    """No DeepSPeed ZeRO; requires the most amount of memory."""

    STAGE_1 = 1
    """ZeRO stage 1 shards the optimizer states across the data parallel group."""

    STAGE_2 = 2
    """ZeRO stage 2 shards the optimizer states and gradients across the data parallel
    group."""

    STAGE_3 = 3
    """ZeRO stage 3 shards the optimizer states, gradients, and model weights across the
    data parallel group."""

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            return self.value < other.value
        return NotImplemented


class LLMAnalysis:
    """Given the specified model, GPU, data type, parallelism
    configuration/implementation, LLMAnalysis estimates the latency and memory usage of
    LLMs for training or inference.

    Refer to the `train` and `infer` entry functions for usage details.
    """

    def __init__(self, model_config: ModelConfig, gpu_config: GPUConfig,
        dtype_config: DtypeConfig=DtypeConfig(), parallelism_config:
        ParallelismConfig=ParallelismConfig(), achieved_tflops: float=None,
        achieved_memory_bandwidth_GBs: float=None, flops_efficiency: float=
        None, hbm_memory_efficiency: float=None,
        intra_node_memory_efficiency: float=INTRA_NODE_MEMORY_EFFICIENCY,
        inter_node_memory_efficiency: float=INTER_NODE_MEMORY_EFFICIENCY
        ) ->None:
        """LLMAnalysis constructor.

        Args:
            model_config (ModelConfig): model configuration
            gpu_config (GPUConfig): GPU configuration
            dtype_config (DtypeConfig, optional): data type configuration. Defaults to DtypeConfig().
            parallelism_config (ParallelismConfig, optional): parallelism configuration. Defaults to ParallelismConfig().
            achieved_tflops (float, optional): achieved TFLOPS per GPU. If specified, will override the flops_efficiency passed in. Defaults to None.
            achieved_memory_bandwidth_GBs (float, optional): achieved GPU memory bandwidth in GB/s. If specified, will override the hbm_memory_efficiency passed in. Defaults to None.
            flops_efficiency (float, optional): flops efficiency, ranging from 0 to 1. Defaults to None.
            hbm_memory_efficiency (float, optional): GPU HBM memory efficiency, ranging from 0 to 1. Defaults to None.
            intra_node_memory_efficiency (float, optional): intra-node memory efficiency, ranging from 0 to 1. Defaults to INTRA_NODE_MEMORY_EFFICIENCY.
            inter_node_memory_efficiency (float, optional): inter-node memory efficiency, ranging from 0 to 1. Defaults to INTER_NODE_MEMORY_EFFICIENCY.
        """
        self.model_config = model_config
        self.gpu_config = gpu_config
        self.dtype_config = dtype_config
        self.parallelism_config = parallelism_config
        
        # Compute flops efficiency
        if achieved_tflops is not None:
            self.flops_efficiency = achieved_tflops / self.gpu_config.tflops_fp32
        else:
            self.flops_efficiency = flops_efficiency if flops_efficiency is not None else 1.0
        
        # Compute memory bandwidth efficiency
        if achieved_memory_bandwidth_GBs is not None:
            self.hbm_memory_efficiency = achieved_memory_bandwidth_GBs / self.gpu_config.memory_bandwidth_GBs
        else:
            self.hbm_memory_efficiency = hbm_memory_efficiency if hbm_memory_efficiency is not None else 1.0
        
        self.intra_node_memory_efficiency = intra_node_memory_efficiency
        self.inter_node_memory_efficiency = inter_node_memory_efficiency

    def update_model_config(self, model_config: ModelConfig) ->None:
        """TODO: Implement this function"""
        self.model_config = model_config

    def update_gpu_config(self, gpu_config: GPUConfig) ->None:
        """TODO: Implement this function"""
        self.gpu_config = gpu_config

    def update_dtype_config(self, dtype_config: DtypeConfig) ->None:
        """TODO: Implement this function"""
        self.dtype_config = dtype_config

    def update_parallelism_config(self, parallelism_config: ParallelismConfig
        ) ->None:
        """TODO: Implement this function"""
        self.parallelism_config = parallelism_config

    def update_intra_node_memory_efficiency(self,
        intra_node_memory_efficiency: float) ->None:
        """TODO: Implement this function"""
        self.intra_node_memory_efficiency = intra_node_memory_efficiency

    def update_inter_node_memory_efficiency(self,
        inter_node_memory_efficiency: float) ->None:
        """TODO: Implement this function"""
        self.inter_node_memory_efficiency = inter_node_memory_efficiency

    def update_float_efficiency(self, flops_efficiency: float) ->None:
        """TODO: Implement this function"""
        self.flops_efficiency = flops_efficiency

    def get_gpu_hbm_bandwidth(self) ->float:
        """TODO: Implement this function"""
        return self.gpu_config.memory_bandwidth_GBs * self.hbm_memory_efficiency

    def get_intra_node_bandwidth(self) ->float:
        """TODO: Implement this function"""
        return self.gpu_config.intra_node_bandwidth_GBs * self.intra_node_memory_efficiency

    def get_inter_node_bandwidth(self) ->float:
        """TODO: Implement this function"""
        return self.gpu_config.inter_node_bandwidth_GBs * self.inter_node_memory_efficiency

    def get_TFLOPS_per_gpu(self) ->float:
        """Get the expected TFLOPS per GPU for the specified data type configuration/GPU
        (adjusted by flops_efficiency)

        Returns:
            float: TFLOPS per GPU
        """
        """TODO: Implement this function"""
        return self.gpu_config.tflops_fp32 * self.flops_efficiency

    def get_pivot(self) ->float:
        """Return the pivot point, defined as (model_weights / hbm_bandwidth) /
        (model_flops / TFLOPS_per_gpu)

        Returns:
            float: pivot point
        """
        """TODO: Implement this function"""
        model_weights = self.get_num_params_total() * self.dtype_config.weight_dtype_bytes
        hbm_bandwidth = self.get_gpu_hbm_bandwidth()
        model_flops = self.get_num_flops_fwd_total(batch_size=1, seq_len=1)
        tflops_per_gpu = self.get_TFLOPS_per_gpu()
        
        return (model_weights / hbm_bandwidth) / (model_flops / (tflops_per_gpu * 1e12))

    def get_num_params_embedding(self, shared_embedding: bool=True) ->int:
        """Get the number of parameters in the embedding layer.

        Args:
            shared_embedding (bool, optional):  whether the output embedding                 shares weights with the input embedding. Defaults to True.

        Returns:
            int: the number of parameters in the embedding layer
        """
        """TODO: Implement this function"""
        vocab_size = self.model_config.vocab_size
        hidden_size = self.model_config.hidden_size
        # Embedding layer: vocab_size * hidden_size
        num_params = vocab_size * hidden_size
        if not shared_embedding:
            # Output embedding also needs vocab_size * hidden_size
            num_params += vocab_size * hidden_size
        return num_params

    def get_num_params_per_layer_attn(self) ->int:
        """Get the number of parameters in the attention linear layers, including the
        query/key/value projection and output matrices.

        Returns:
            int: the number of parameters in the attention linear layers
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        num_heads = self.model_config.num_heads
        head_dim = hidden_size // num_heads
        
        # Q, K, V projections: 3 * hidden_size * hidden_size
        # Output projection: hidden_size * hidden_size
        num_params = 4 * hidden_size * hidden_size
        
        return num_params

    def get_num_params_per_layer_mlp(self) ->int:
        """Get the number of parameters in the MLP linear layers, including the
        intermediate and output matrices.

        Returns:
            int: the number of parameters in the two MLP linear layers
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        intermediate_size = self.model_config.intermediate_size
        
        # First linear layer: hidden_size * intermediate_size
        # Second linear layer: intermediate_size * hidden_size
        num_params = hidden_size * intermediate_size + intermediate_size * hidden_size
        
        # Check for gated linear units (SwiGLU)
        if hasattr(self.model_config, 'gated_linear_units') and self.model_config.gated_linear_units:
            # Additional gate projection: hidden_size * intermediate_size
            num_params += hidden_size * intermediate_size
        
        return num_params

    def get_num_params_per_layer_router(self) ->int:
        """TODO: Implement this function"""
        if not hasattr(self.model_config, 'moe_num_experts') or self.model_config.moe_num_experts == 1:
            return 0
        
        hidden_size = self.model_config.hidden_size
        num_experts = self.model_config.moe_num_experts
        top_k = self.model_config.moe_top_k if hasattr(self.model_config, 'moe_top_k') else 2
        
        # Router: hidden_size * num_experts
        return hidden_size * num_experts

    def get_num_params_per_layer_layernorm(self) ->int:
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        # Two layernorms per layer: pre-attention and pre-MLP
        # Each layernorm has 2 * hidden_size parameters (gamma and beta)
        return 2 * hidden_size * 2

    def get_num_params_last_layernorm(self) ->int:
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        # Final layernorm: 2 * hidden_size
        return 2 * hidden_size

    def get_num_params_per_layer(self) ->int:
        """Get the number of parameters in a transformer layer, including the attention
        and MLP linear layers.

        Returns:
            int: the number of parameters in a transformer layer
        """
        """TODO: Implement this function"""
        return (self.get_num_params_per_layer_attn() + 
                self.get_num_params_per_layer_mlp() + 
                self.get_num_params_per_layer_layernorm() +
                self.get_num_params_per_layer_router())

    def get_num_active_params_per_layer(self) ->int:
        """Get the number of active parameters in a transformer layer, including the
        attention and MoE MLP linear layers.

        Returns:
            int: the number of parameters in a transformer layer
        """
        """TODO: Implement this function"""
        num_params = self.get_num_params_per_layer_attn() + self.get_num_params_per_layer_layernorm()
        
        # Add MoE MLP params if applicable
        if hasattr(self.model_config, 'moe_num_experts') and self.model_config.moe_num_experts > 1:
            hidden_size = self.model_config.hidden_size
            intermediate_size = self.model_config.intermediate_size
            num_experts = self.model_config.moe_num_experts
            top_k = self.model_config.moe_top_k if hasattr(self.model_config, 'moe_top_k') else 2
            
            # MLP with MoE: first linear + gate, then expert routing
            mlp_params = hidden_size * intermediate_size + intermediate_size * hidden_size
            if hasattr(self.model_config, 'gated_linear_units') and self.model_config.gated_linear_units:
                mlp_params += hidden_size * intermediate_size
            
            # Active params = non-expert params + (expert_params * top_k / num_experts)
            expert_params = mlp_params
            num_params += expert_params * top_k / num_experts
        else:
            num_params += self.get_num_params_per_layer_mlp()
        
        return int(num_params)

    def get_num_params_total(self) ->int:
        """Get the total number of parameters in the model, including all the
        transformer layers and the embedding layer.

        Returns:
            int: the total number of parameters in the model
        """
        """TODO: Implement this function"""
        num_layers = self.model_config.num_layers
        num_params = (num_layers * self.get_num_params_per_layer() + 
                      self.get_num_params_embedding())
        return num_params

    def get_num_active_params_total(self) ->int:
        """Get the total number of parameters in the model, including all the
        transformer layers and the embedding layer.

        Returns:
            int: the total number of parameters in the model
        """
        """TODO: Implement this function"""
        num_layers = self.model_config.num_layers
        num_params = (num_layers * self.get_num_active_params_per_layer() + 
                      self.get_num_params_embedding())
        return int(num_params)

    def get_weight_memory_per_layer(self, is_sharded: bool=False, ds_zero:
        DSZeRO=DSZeRO.NONE, return_breakdown: bool=False) ->Union[float, tuple
        ]:
        """Get the memory (in bytes) required to store the weights of a transformer
        layer, given the number of parameters in a transformer layer, the data type used
        for the weights, the tensor parallelism size, and the DeepSpeed ZeRO stage. WIth
        ZeRO Stage 3, the weights are sharded across data parallel groups.

        Args:
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled).

        Returns:
            Union[float, tuple]: the memory (in bytes) required to store the weights of a transformer layer, or a tuple of its breakdown
        """
        """TODO: Implement this function"""
        num_params = self.get_num_params_per_layer()
        tp_size = self.parallelism_config.tp_size
        dp_size = self.parallelism_config.dp_size
        
        # Weight memory
        weight_memory = num_params * self.dtype_config.weight_dtype_bytes
        
        # Tensor parallelism sharding
        if is_sharded or tp_size > 1:
            weight_memory = weight_memory / tp_size
        
        # ZeRO Stage 3 shards across data parallel groups
        if ds_zero == DSZeRO.STAGE_3:
            weight_memory = weight_memory / dp_size
        
        if return_breakdown:
            return weight_memory, {'weight_memory': weight_memory}
        return weight_memory

    def get_weight_memory_last_layernorm(self, ds_zero: DSZeRO=DSZeRO.NONE):
        """TODO: Implement this function"""
        num_params = self.get_num_params_last_layernorm()
        tp_size = self.parallelism_config.tp_size
        dp_size = self.parallelism_config.dp_size
        
        weight_memory = num_params * self.dtype_config.weight_dtype_bytes
        
        if tp_size > 1:
            weight_memory = weight_memory / tp_size
        
        if ds_zero == DSZeRO.STAGE_3:
            weight_memory = weight_memory / dp_size
        
        return weight_memory

    def get_memory_optimizer_state_and_gradient_embedding(self,
        master_weights_dtype_bytes: int=BYTES_FP32, other_op_bytes: int=
        None, ds_zero: DSZeRO=DSZeRO.NONE) ->tuple:
        """TODO: Implement this function"""
        num_params = self.get_num_params_embedding(shared_embedding=False)
        tp_size = self.parallelism_config.tp_size
        dp_size = self.parallelism_config.dp_size
        
        if other_op_bytes is None:
            other_op_bytes = 8  # Adam default
        
        # Memory for gradients
        gradient_memory = num_params * master_weights_dtype_bytes
        
        # Memory for master weights
        master_weights_memory = num_params * master_weights_dtype_bytes
        
        # Memory for optimizer states (momentum + variance for Adam)
        optimizer_state_memory = num_params * other_op_bytes * 2
        
        # Sharding
        if tp_size > 1:
            gradient_memory = gradient_memory / tp_size
            master_weights_memory = master_weights_memory / tp_size
            optimizer_state_memory = optimizer_state_memory / tp_size
        
        if ds_zero == DSZeRO.STAGE_1 or ds_zero == DSZeRO.STAGE_2 or ds_zero == DSZeRO.STAGE_3:
            optimizer_state_memory = optimizer_state_memory / dp_size
        
        if ds_zero == DSZeRO.STAGE_2 or ds_zero == DSZeRO.STAGE_3:
            gradient_memory = gradient_memory / dp_size
        
        return gradient_memory + master_weights_memory + optimizer_state_memory, (
            gradient_memory, master_weights_memory, optimizer_state_memory)

    def get_memory_optimizer_state_and_gradient_per_layer(self,
        master_weights_dtype_bytes: int=BYTES_FP32, other_op_bytes: int=
        None, ds_zero: DSZeRO=DSZeRO.NONE) ->tuple:
        """Get the memory (in bytes) required to store the gradients and optimizer
        states of a transformer layer. The optimizer states include the master weights
        and other states such as momentum. The gradients need to be upcasted to the same
        data type as the optimizer master weights before being applied.

        The default assumes using Adam optimizer (https://arxiv.org/abs/1412.6980), which requires the full-precision master weights (`master_weights_dtype_bytes=4`), momentum and variance (`other_op_bytes=8`).
        For other optimizers, use `master_weights_dtype_bytes` and `other_op_bytes` to express the bytes needed. For example, with lion optimizer (https://arxiv.org/abs/2302.06675), `other_op_bytes = 4` as it only requires FP32 momentum.

        With DeepSpeed ZeRO stage 1 and above, the optimizer states are sharded across data parallel groups.
        With ZeRO stage 2 and above, the gradients are sharded across the data parallel group.
        With FSDP SHARD_GRAD_OP or FULL_SHARD, the gradients and optimizer states are sharded across data parallel groups.

        Args:
            master_weights_dtype_bytes (int): the number of bytes in the data type for the optimizer master weights. Defaults to BYTES_FP32.
            other_op_bytes (int): the number of bytes in the optimizer state. Defaults to None, which assumes using Adam optimizer.
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled, no sharding).

        Returns:
            tuple: a tuple of the memory (in bytes) required to store the optimizer states and gradients of a transformer layer
        """
        """TODO: Implement this function"""
        num_params = self.get_num_params_per_layer()
        tp_size = self.parallelism_config.tp_size
        dp_size = self.parallelism_config.dp_size
        
        if other_op_bytes is None:
            other_op_bytes = 8  # Adam default
        
        # Memory for gradients
        gradient_memory = num_params * master_weights_dtype_bytes
        
        # Memory for master weights
        master_weights_memory = num_params * master_weights_dtype_bytes
        
        # Memory for optimizer states (momentum + variance for Adam)
        optimizer_state_memory = num_params * other_op_bytes * 2
        
        # Sharding
        if tp_size > 1:
            gradient_memory = gradient_memory / tp_size
            master_weights_memory = master_weights_memory / tp_size
            optimizer_state_memory = optimizer_state_memory / tp_size
        
        if ds_zero == DSZeRO.STAGE_1 or ds_zero == DSZeRO.STAGE_2 or ds_zero == DSZeRO.STAGE_3:
            optimizer_state_memory = optimizer_state_memory / dp_size
        
        if ds_zero == DSZeRO.STAGE_2 or ds_zero == DSZeRO.STAGE_3:
            gradient_memory = gradient_memory / dp_size
        
        return gradient_memory + master_weights_memory + optimizer_state_memory, (
            gradient_memory, master_weights_memory, optimizer_state_memory)

    def get_memory_optimizer_state_and_gradient_last_layernorm(self,
        master_weights_dtype_bytes: int=BYTES_FP32, other_op_bytes: int=
        None, ds_zero: DSZeRO=DSZeRO.NONE) ->tuple:
        """TODO: Implement this function"""
        num_params = self.get_num_params_last_layernorm()
        tp_size = self.parallelism_config.tp_size
        dp_size = self.parallelism_config.dp_size
        
        if other_op_bytes is None:
            other_op_bytes = 8
        
        gradient_memory = num_params * master_weights_dtype_bytes
        master_weights_memory = num_params * master_weights_dtype_bytes
        optimizer_state_memory = num_params * other_op_bytes * 2
        
        if tp_size > 1:
            gradient_memory = gradient_memory / tp_size
            master_weights_memory = master_weights_memory / tp_size
            optimizer_state_memory = optimizer_state_memory / tp_size
        
        if ds_zero == DSZeRO.STAGE_1 or ds_zero == DSZeRO.STAGE_2 or ds_zero == DSZeRO.STAGE_3:
            optimizer_state_memory = optimizer_state_memory / dp_size
        
        if ds_zero == DSZeRO.STAGE_2 or ds_zero == DSZeRO.STAGE_3:
            gradient_memory = gradient_memory / dp_size
        
        return gradient_memory + master_weights_memory + optimizer_state_memory, (
            gradient_memory, master_weights_memory, optimizer_state_memory)

    def get_memory_embedding(self, ds_zero: DSZeRO=DSZeRO.NONE, is_sharded:
        bool=True) ->float:
        """Get the memory (in bytes) required to store the embedding layer, given the
        number of parameters in the embedding layer, the data type (defaults to FP32)
        used for the weights, and the tensor parallelism size (Megatron-LM partitions
        the embedding layer across the tensor parallel groups).

        Args:
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled, no sharding).

        Returns:
            float: the memory (in bytes) required to store the embedding layer
        """
        """TODO: Implement this function"""
        num_params = self.get_num_params_embedding(shared_embedding=False)
        tp_size = self.parallelism_config.tp_size
        dp_size = self.parallelism_config.dp_size
        
        memory = num_params * self.dtype_config.weight_dtype_bytes
        
        if is_sharded or tp_size > 1:
            memory = memory / tp_size
        
        if ds_zero == DSZeRO.STAGE_3:
            memory = memory / dp_size
        
        return memory

    def get_activation_memory_per_layer_attn(self, batch_size: int, seq_len:
        int, is_inference: bool=True, flash_attn: bool=True,
        softmax_dropout: bool=False, attn_dropout: bool=True,
        activation_recomputation: ActivationRecomputation=
        ActivationRecomputation.NONE) ->float:
        """Get the memory (in bytes) required to store the activations of the
        attention in a transformer layer, given the batch size, sequence
        length, whether it is inference or training, the activation
        recomputation strategy, and the activation data type. The `attn`
        activations include the input to Q/K/V gemm, QK^T matrix multiply,
        softmax, softmax dropout attention over V, the input to the attention
        output Gemm; if training, also include the softmax dropout mask and
        attention dropout mask; Refer to https://arxiv.org/abs/2205.05198 for
        details.

        Args:
            batch_size (int): micro batch size
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Defaults to True.
            flash_attn (bool, optional): whether to use Flash Attention. Defaults to True.
            softmax_dropout (bool, optional): whether to apply dropout after softmax. Defaults to False.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.

        Returns:
            float: the memory (in bytes) required to store the activations of the attention in a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        num_heads = self.model_config.num_heads
        head_dim = hidden_size // num_heads
        
        # Activation memory for attention
        # Q/K/V inputs: batch_size * seq_len * hidden_size
        # QK^T: batch_size * num_heads * seq_len * seq_len
        # Attention output: batch_size * seq_len * hidden_size
        
        bytes_per_element = self.dtype_config.activation_dtype_bytes
        
        # Input to Q/K/V
        qkv_input_memory = batch_size * seq_len * hidden_size * bytes_per_element
        
        if flash_attn:
            # Flash attention reduces activation memory
            # Only need to store Q, K, V
            qkv_memory = 3 * batch_size * seq_len * hidden_size * bytes_per_element
            output_memory = batch_size * seq_len * hidden_size * bytes_per_element
            total_memory = qkv_memory + output_memory
        else:
            # Full attention needs more memory
            # Q, K, V, QK^T, attention output
            qkv_memory = 3 * batch_size * seq_len * hidden_size * bytes_per_element
            qk_t_memory = batch_size * num_heads * seq_len * seq_len * bytes_per_element
            attn_output_memory = batch_size * seq_len * hidden_size * bytes_per_element
            total_memory = qkv_memory + qk_t_memory + attn_output_memory
        
        # Training needs additional memory
        if not is_inference:
            # Dropout mask if applicable
            if softmax_dropout or attn_dropout:
                total_memory += batch_size * num_heads * seq_len * seq_len * bytes_per_element
        
        # Activation recomputation
        if activation_recomputation == ActivationRecomputation.ATTN_COMPUTE:
            # Only checkpoint attention computation
            total_memory = qkv_input_memory
        elif activation_recomputation == ActivationRecomputation.ATTN:
            # Checkpoint input to attention
            total_memory = 0
        elif activation_recomputation == ActivationRecomputation.NORM_ATTN_NORM:
            # Checkpoint input to norm-attn-norm
            total_memory = 0
        elif activation_recomputation == ActivationRecomputation.FULL:
            # Full recomputation
            total_memory = 0
        
        return total_memory

    def get_activation_memory_per_layer_mlp(self, batch_size: int, seq_len:
        int, is_inference: bool=True, activation_recomputation:
        ActivationRecomputation=ActivationRecomputation.NONE,
        mlp_activation_quant_bits: int=None, mlp_1linear_quant_bits: int=
        None, mlp_gelu_input_quant_bits: int=None, mlp_2linear_quant_bits:
        int=None, recompute_gelu: bool=False, gated_linear_units: bool=
        False, with_dropout: bool=False) ->float:
        """Get the memory (in bytes) required to store the activations of the
        MLP in a transformer layer, given the batch size, sequence length, and
        whether it is inference or training, the activation recomputation
        strategy, and the activation data type. The `mlp` activations include
        the input to the two linear layers. Refer to
        https://arxiv.org/abs/2205.05198 for details.

        Args:
            batch_size (int): micro batch size
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Defaults to True.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.
            mlp_activation_quant_bits (int, optional): number of bits to quantize MLP activations; if set, override the values for mlp_1linear_quant_bits, mlp_gelu_input_quant_bits and mlp_2linear_quant_bits. Defaults to None.
            mlp_1linear_quant_bits (int, optional): number of bits to quantize the input activations of the first linear layer. Defaults to None.
            mlp_gelu_input_quant_bits (int, optional): number of bits to quantize the GELU input activations. Defaults to None.
            mlp_2linear_quant_bits (int, optional): number of bits to quantize the input activations of the second linear layer. Defaults to None.
            recompute_gelu (bool, optional): whether to recompute gelu in backward pass.
            gated_linear_units (bool, optional): whether to use gated linear units.

        Returns:
            float: the memory (in bytes) required to store the activations of the MLP in a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        intermediate_size = self.model_config.intermediate_size
        
        # Determine bytes per element
        if mlp_activation_quant_bits is not None:
            bytes_per_element = mlp_activation_quant_bits // 8
        elif mlp_1linear_quant_bits is not None:
            bytes_per_element = mlp_1linear_quant_bits // 8
        else:
            bytes_per_element = self.dtype_config.activation_dtype_bytes
        
        # MLP activations
        # Input to first linear layer
        first_linear_input_memory = batch_size * seq_len * hidden_size * bytes_per_element
        
        # Input to GELU (after first linear)
        gelu_input_memory = batch_size * seq_len * intermediate_size * bytes_per_element
        
        # Input to second linear layer (after GELU)
        second_linear_input_memory = batch_size * seq_len * intermediate_size * bytes_per_element
        
        total_memory = first_linear_input_memory + gelu_input_memory + second_linear_input_memory
        
        # Training needs additional memory
        if not is_inference and with_dropout:
            total_memory += batch_size * seq_len * intermediate_size * bytes_per_element
        
        # Activation recomputation
        if activation_recomputation == ActivationRecomputation.ATTN:
            # Checkpoint input to attention (not MLP)
            pass
        elif activation_recomputation == ActivationRecomputation.NORM_ATTN_NORM:
            # Checkpoint input to norm-attn-norm
            pass
        elif activation_recomputation == ActivationRecomputation.FULL:
            total_memory = 0
        
        # GELU recomputation
        if recompute_gelu and not is_inference:
            total_memory -= gelu_input_memory
        
        return total_memory

    def get_activation_memory_per_layernorm(self, batch_size: int, seq_len:
        int, dtype_bytes: int=BYTES_FP32) ->float:
        """Get the memory (in bytes) required to store the activations of a
        single layernorm in a transformer layer, given the batch size, sequence
        length. Refer to https://arxiv.org/abs/2205.05198 for details.

        Args:
            batch_size (int): micro batch size
            seq_len (int): sequence length
            dtype_bytes (int, optional): number of bytes in the data type for the                 layernorm activation. Defaults to BYTES_FP32. Need to be at least FP16 to maintain accuracy.

        Returns:
            float: the memory (in bytes) required to store the activations of a single layernorm in a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        return batch_size * seq_len * hidden_size * dtype_bytes

    def get_activation_memory_input_embedding(self, batch_size: int,
        seq_len: int) ->float:
        """Get the memory (in bytes) required to store the activations of output embedding (logits)"""
        """TODO: Implement this function"""
        vocab_size = self.model_config.vocab_size
        hidden_size = self.model_config.hidden_size
        return batch_size * seq_len * hidden_size * self.dtype_config.activation_dtype_bytes

    def get_activation_memory_output_embedding(self, batch_size: int,
        seq_len: int) ->float:
        """Get the memory (in bytes) required to store the activations of output embedding (logits)"""
        """TODO: Implement this function"""
        vocab_size = self.model_config.vocab_size
        return batch_size * seq_len * vocab_size * self.dtype_config.activation_dtype_bytes

    def get_loss_bwd_memory(self, batch_size: int, seq_len: int) ->float:
        """Get the temporary memory (in bytes) required for the backward pass of the loss function"""
        """TODO: Implement this function"""
        # Loss backward typically needs memory for logits gradient
        vocab_size = self.model_config.vocab_size
        return batch_size * seq_len * vocab_size * self.dtype_config.activation_dtype_bytes

    def get_activation_memory_per_layer(self, batch_size: int, seq_len: int,
        is_inference: bool=True, activation_recomputation:
        ActivationRecomputation=ActivationRecomputation.NONE,
        layernorm_dtype_bytes: int=BYTES_FP32, flash_attn: bool=True,
        softmax_dropout: bool=False, mlp_activation_quant_bits: int=None,
        mlp_1linear_quant_bits: int=None, mlp_gelu_input_quant_bits: int=
        None, mlp_2linear_quant_bits: int=None, mlp_recompute_gelu: bool=
        False, return_breakdown: bool=False) ->Union[float, tuple]:
        """Get the memory (in bytes) required to store the activations of a
        transformer layer, given the batch size, sequence length, and whether
        it is inference or training, the activation recomputation strategy, and
        the activation data type. Refer to https://arxiv.org/abs/2205.05198 for
        details. For inference, this assumes the maximum tensor buffer reuse.

        Args:
            batch_size (int):
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Return the max memory activation tensor size between layernorm/attn/mlp. Defaults to True.
            activation_recomputation (ActivationRecomputation, optional):                 activation recomputation strategy. Defaults to ActivationRecomputation.NONE.
            layernorm_dtype_bytes (int, optional): number of bytes in the data type for                 the layernorm activations. Defaults to BYTES_FP32. Often has to be FP32 in training to maintain model accuracy.
            flash_attn (bool, optional): whether to use Flash Attention. Defaults to True.
            softmax_dropout (bool, optional): whether to apply dropout after softmax. Defaults to False.
            mlp_activation_quant_bits (int, optional): number of bits to quantize MLP activations; if set, override the values for mlp_1linear_quant_bits, mlp_gelu_input_quant_bits and mlp_2linear_quant_bits. Defaults to None.
            mlp_1linear_quant_bits (int, optional): number of bits to quantize the input activations of the first linear layer. Defaults to None.
            mlp_gelu_input_quant_bits (int, optional): number of bits to quantize the GELU input activations. Defaults to None.
            mlp_2linear_quant_bits (int, optional): number of bits to quantize the input activations of the second linear layer. Defaults to None.            mlp_recompute_gelu (bool, optional): whether to recompute the gelu activation in the MLP backward pass. Defaults to False.
        Returns:
            Union[float, tuple]: the memory (in bytes) required to store the activations of a transformer layer or a tuple of its breakdown
        """
        """TODO: Implement this function"""
        # Get memory for each component
        layernorm_memory = self.get_activation_memory_per_layernorm(batch_size, seq_len, layernorm_dtype_bytes)
        attn_memory = self.get_activation_memory_per_layer_attn(
            batch_size, seq_len, is_inference, flash_attn, softmax_dropout,
            activation_recomputation=activation_recomputation)
        mlp_memory = self.get_activation_memory_per_layer_mlp(
            batch_size, seq_len, is_inference, activation_recomputation,
            mlp_activation_quant_bits, mlp_1linear_quant_bits, mlp_gelu_input_quant_bits,
            mlp_2linear_quant_bits, mlp_recompute_gelu)
        
        if is_inference:
            # For inference, return max (assuming buffer reuse)
            total_memory = max(layernorm_memory, attn_memory, mlp_memory)
        else:
            # For training, sum all
            total_memory = layernorm_memory * 2 + attn_memory + mlp_memory
        
        if return_breakdown:
            return total_memory, {
                'layernorm': layernorm_memory,
                'attention': attn_memory,
                'mlp': mlp_memory
            }
        return total_memory

    def get_memory_kv_cache_per_layer(self, batch_size: int, seq_len: int,
        kv_cache_dtype_bytes: int=None) ->float:
        """Get the memory (in bytes) required to store the key and value cache for a
        transformer layer in inference, given the batch size, sequence length,
        activation data type, and tensor parallelism size.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            kv_cache_dtype_bytes (int, optional): number of bytes in the data type for the kv_cache. Defaults to None. Often has to be at least FP16 in inference to maintain model accuracy.

        Returns:
            float: the memory (in bytes) required to store the key and value cache for a transformer layer in inference
        """
        """TODO: Implement this function"""
        if kv_cache_dtype_bytes is None:
            kv_cache_dtype_bytes = self.dtype_config.kv_cache_dtype_bytes
        
        hidden_size = self.model_config.hidden_size
        num_heads = self.model_config.num_heads
        head_dim = hidden_size // num_heads
        tp_size = self.parallelism_config.tp_size
        
        # KV cache: 2 * batch_size * seq_len * num_heads * head_dim * (num_heads / tp_size)
        # (key and value, per layer, sharded across tp)
        num_heads_per_tp = num_heads // tp_size
        kv_cache_memory = 2 * batch_size * seq_len * num_heads_per_tp * head_dim * kv_cache_dtype_bytes
        
        return kv_cache_memory

    def get_num_flops_fwd_per_layer_attn(self, batch_size: int, seq_len: int
        ) ->int:
        """Get the number of floating point operations (flops) for the forward pass of
        the attention module in a transformer layer, given the batch size and sequence
        length. The count is model-specific and does not depend on the parallelism
        strategy.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            int: the number of floating point operations for the forward pass of the attention module in a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        num_heads = self.model_config.num_heads
        head_dim = hidden_size // num_heads
        
        # QKV projection: 3 * batch_size * seq_len * hidden_size * hidden_size
        qkv_flops = 3 * batch_size * seq_len * hidden_size * hidden_size * 2
        
        # QK^T: batch_size * num_heads * seq_len * seq_len * head_dim * 2
        qk_t_flops = batch_size * num_heads * seq_len * seq_len * head_dim * 2
        
        # Softmax: batch_size * num_heads * seq_len * seq_len
        softmax_flops = batch_size * num_heads * seq_len * seq_len
        
        # Attention over V: batch_size * num_heads * seq_len * seq_len * head_dim * 2
        attn_v_flops = batch_size * num_heads * seq_len * seq_len * head_dim * 2
        
        # Output projection: batch_size * seq_len * hidden_size * hidden_size * 2
        output_flops = batch_size * seq_len * hidden_size * hidden_size * 2
        
        total_flops = qkv_flops + qk_t_flops + softmax_flops + attn_v_flops + output_flops
        return int(total_flops)

    def get_num_flops_fwd_per_layer_mlp(self, batch_size: int, seq_len: int
        ) ->int:
        """Get the number of floating point operations (flops) for the forward pass of
        the MLP module in a transformer layer, given the batch size and sequence length.
        The count is model-specific and does not depend on the parallelism strategy.s.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            int: the number of floating point operations for the forward pass of the MLP module in a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        intermediate_size = self.model_config.intermediate_size
        
        # First linear layer: batch_size * seq_len * hidden_size * intermediate_size * 2
        first_linear_flops = batch_size * seq_len * hidden_size * intermediate_size * 2
        
        # GELU (approximate): batch_size * seq_len * intermediate_size
        gelu_flops = batch_size * seq_len * intermediate_size
        
        # Second linear layer: batch_size * seq_len * intermediate_size * hidden_size * 2
        second_linear_flops = batch_size * seq_len * intermediate_size * hidden_size * 2
        
        total_flops = first_linear_flops + gelu_flops + second_linear_flops
        return int(total_flops)

    def get_num_flops_fwd_per_layer(self, batch_size: int, seq_len: int) ->int:
        """Get the number of floating point operations (flops) for the forward pass of a
        transformer layer, given the batch size and sequence length. The count is model-
        specific and does not depend on the parallelism strategy.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            int: the number of floating point operations for the forward pass of a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        
        # Two layernorms per layer
        layernorm_flops = 2 * batch_size * seq_len * hidden_size * 2
        
        attn_flops = self.get_num_flops_fwd_per_layer_attn(batch_size, seq_len)
        mlp_flops = self.get_num_flops_fwd_per_layer_mlp(batch_size, seq_len)
        
        return int(layernorm_flops + attn_flops + mlp_flops)

    def get_num_flops_fwd_total(self, batch_size: int, seq_len: int) ->int:
        """Get the number of floating point operations (flops) for the forward pass of
        the entire transformer, given the batch size and sequence length. The count is
        model-specific and does not depend on the parallelism strategy.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            int: the number of floating point operations for the forward pass of the entire transformer
        """
        """TODO: Implement this function"""
        num_layers = self.model_config.num_layers
        
        # Embedding and output embedding
        embedding_flops = 0  # Embedding is usually lookup, not compute intensive
        
        # Output embedding (logits computation)
        vocab_size = self.model_config.vocab_size
        hidden_size = self.model_config.hidden_size
        output_embedding_flops = batch_size * seq_len * hidden_size * vocab_size * 2
        
        # Transformer layers
        layers_flops = num_layers * self.get_num_flops_fwd_per_layer(batch_size, seq_len)
        
        return int(embedding_flops + layers_flops + output_embedding_flops)

    def get_num_flops_bwd_total(self, batch_size: int, seq_len: int) ->int:
        """Get the number of floating point operations (flops) for the backward pass of
        the entire transformer, estimated as the twice the number of flops for the
        forward pass. The count is model-specific and does not depend on the parallelism
        strategy.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            int: the number of floating point operations for the backward pass of the entire transformer
        """
        """TODO: Implement this function"""
        # Backward pass is approximately 2x forward pass
        return int(2 * self.get_num_flops_fwd_total(batch_size, seq_len))

    def get_num_flops_total_attn_compute(self, batch_size: int, seq_len: int
        ) ->int:
        """Get the number of floating point operations (flops) for recomputation when
        selectively checkpointing the attention computation
        (QK^T matrix multiply, softmax, softmax dropout, and attention over V.).
        The count is model-specific and does not depend on the parallelism strategy.
        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            int: the number of floating point operations for recomputation when using selective activation recomputation
        """
        """TODO: Implement this function"""
        num_heads = self.model_config.num_heads
        head_dim = self.model_config.hidden_size // num_heads
        
        # QK^T: batch_size * num_heads * seq_len * seq_len * head_dim * 2
        qk_t_flops = batch_size * num_heads * seq_len * seq_len * head_dim * 2
        
        # Softmax: batch_size * num_heads * seq_len * seq_len
        softmax_flops = batch_size * num_heads * seq_len * seq_len
        
        # Attention over V: batch_size * num_heads * seq_len * seq_len * head_dim * 2
        attn_v_flops = batch_size * num_heads * seq_len * seq_len * head_dim * 2
        
        return int(qk_t_flops + softmax_flops + attn_v_flops)

    def get_latency_fwd_per_layer_attn(self, batch_size: int, seq_len: int,
        is_inference: bool=True, activation_recomputation:
        ActivationRecomputation=ActivationRecomputation.NONE) ->float:
        """Get the latency for the forward pass of the attention module in a transformer
        layer, given the batch size and sequence length. The latency is the max of the
        compute latency and the memory latency, assuming the compute and memory
        operations are perfectly overlapped.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Defaults to True.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.

        Returns:
            float: the latency in seconds for the forward pass of the attention module in a transformer layer
        """
        """TODO: Implement this function"""
        flops = self.get_num_flops_fwd_per_layer_attn(batch_size, seq_len)
        tflops_per_gpu = self.get_TFLOPS_per_gpu()
        
        # Compute latency
        compute_latency = flops / (tflops_per_gpu * 1e12)
        
        # Memory latency
        activation_memory = self.get_activation_memory_per_layer_attn(
            batch_size, seq_len, is_inference, activation_recomputation=activation_recomputation)
        hbm_bandwidth = self.get_gpu_hbm_bandwidth()
        memory_latency = activation_memory / (hbm_bandwidth * 1e9)
        
        # Latency is max of compute and memory latency
        return max(compute_latency, memory_latency)

    def get_latency_fwd_per_layer_mlp_moe_alltoall(self, batch_size: int,
        seq_len: int) ->float:
        """TODO: Implement this function"""
        if not hasattr(self.model_config, 'moe_num_experts') or self.model_config.moe_num_experts == 1:
            return 0.0
        
        num_experts = self.model_config.moe_num_experts
        ep_size = self.parallelism_config.ep_size
        
        # All-to-all communication for MoE
        hidden_size = self.model_config.hidden_size
        intermediate_size = self.model_config.intermediate_size
        
        # Amount of data to send per expert
        data_per_expert = batch_size * seq_len * intermediate_size * self.dtype_config.activation_dtype_bytes
        
        # All-to-all latency (simplified model)
        intra_node_bw = self.get_intra_node_bandwidth()
        
        # Each GPU sends to (num_experts - 1) other GPUs
        num_peers = max(1, num_experts // ep_size - 1)
        latency = (data_per_expert * num_peers) / (intra_node_bw * 1e9)
        
        return latency

    def get_latency_fwd_per_layer_mlp(self, batch_size: int, seq_len: int,
        is_inference: bool=True, activation_recomputation:
        ActivationRecomputation=ActivationRecomputation.NONE) ->float:
        """Get the latency for the forward pass of the MLP module in a transformer
        layer, given the batch size and sequence length. The latency is the max of the
        compute latency and the memory latency, assuming the compute and memory
        operations are perfectly overlapped.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Defaults to True.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.

        Returns:
            float: the latency in seconds for the forward pass of the MLP module in a transformer layer
        """
        """TODO: Implement this function"""
        flops = self.get_num_flops_fwd_per_layer_mlp(batch_size, seq_len)
        tflops_per_gpu = self.get_TFLOPS_per_gpu()
        
        # Compute latency
        compute_latency = flops / (tflops_per_gpu * 1e12)
        
        # Memory latency
        activation_memory = self.get_activation_memory_per_layer_mlp(
            batch_size, seq_len, is_inference, activation_recomputation)
        hbm_bandwidth = self.get_gpu_hbm_bandwidth()
        memory_latency = activation_memory / (hbm_bandwidth * 1e9)
        
        # Add MoE all-to-all latency if applicable
        moe_latency = self.get_latency_fwd_per_layer_mlp_moe_alltoall(batch_size, seq_len)
        
        return max(compute_latency, memory_latency) + moe_latency

    def get_latency_fwd_per_layernorm(self, batch_size: int, seq_len: int,
        dtype_bytes: int=BYTES_FP32) ->float:
        """Get the latency for the forward pass of a single layernorm in a transformer
        layer, given the batch size, sequence length, and data type. The latency is
        the memory latency as layernorm is a memory-bound operation.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            dtype_bytes (int, optional): number of bytes in the data type for the layernorm activation. Defaults to BYTES_FP32. Need to be at least FP16 to maintain accuracy.

        Returns:
            float: the latency in seconds for the forward pass of a single layernorm in a transformer layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        activation_memory = batch_size * seq_len * hidden_size * dtype_bytes
        hbm_bandwidth = self.get_gpu_hbm_bandwidth()
        return activation_memory / (hbm_bandwidth * 1e9)

    def get_latency_fwd_per_tp_comm(self, batch_size: int, seq_len: int,
        dtype_bytes: int) ->float:
        """Get the latency of a single allreduce communication across the tensor
        parallel group in the forward pass of a transformer layer, given the batch size,
        sequence length, and data type, and assuming  a ring allreduce implementation.
        The latency is the max of the latency for the allreduce and the minimum message
        latency through intra-node connect (Note that tensor parallelism size <= number
        of GPUs per node).

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            dtype_bytes (int): number of bytes in the data type

        Returns:
            float: the latency in seconds for a single allreduce communication across the tensor parallel group in the forward pass of a transformer layer
        """
        """TODO: Implement this function"""
        tp_size = self.parallelism_config.tp_size
        if tp_size <= 1:
            return 0.0
        
        hidden_size = self.model_config.hidden_size
        
        # Amount of data to allreduce
        data_size = batch_size * seq_len * hidden_size * dtype_bytes
        
        # Ring allreduce latency
        intra_node_bw = self.get_intra_node_bandwidth()
        
        # For ring allreduce: 2 * (k-1) / k * data_size / bandwidth
        # Simplified: 2 * data_size / bandwidth
        allreduce_latency = 2 * data_size / (intra_node_bw * 1e9)
        
        # Minimum message latency (simplified)
        min_msg_latency = 0.000001  # 1 microsecond
        
        return max(allreduce_latency, min_msg_latency)

    def get_latency_fwd_per_layer_shared_dp_comm(self) ->float:
        """TODO: Implement this function"""
        # Shared data parallel communication (e.g., for embedding allreduce)
        return 0.0

    def get_latency_fwd_per_layer(self, batch_size: int, seq_len: int,
        is_inference: bool=True, activation_recomputation:
        ActivationRecomputation=ActivationRecomputation.NONE,
        layernorm_dtype_bytes: int=BYTES_FP32, ds_zero: DSZeRO=DSZeRO.NONE
        ) ->tuple:
        """Get the latency for the forward pass of a transformer layer, given the batch
        size, sequence length, training or inference, activation recomputation strategy,
        and layernorm data type. The latency is the sum of the latency for the attention
        module, MLP module, two layernorms, and two (Megatron-LM tp implementation)
        allreduce communications across the tensor parallel group.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Defaults to True.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.
            layernorm_dtype_bytes (int, optional): number of bytes in the data type for the layernorm activations. Defaults to BYTES_FP32. Often has to be FP32 in training to maintain model accuracy.
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled).

        Returns:
            tuple: a tuple of the latency in seconds for the forward pass of a transformer layer and its breakdown dict
        """
        """TODO: Implement this function"""
        breakdown = {}
        
        # Layernorm 1
        layernorm1_latency = self.get_latency_fwd_per_layernorm(batch_size, seq_len, layernorm_dtype_bytes)
        breakdown['layernorm1'] = layernorm1_latency
        
        # Attention
        attn_latency = self.get_latency_fwd_per_layer_attn(
            batch_size, seq_len, is_inference, activation_recomputation)
        breakdown['attention'] = attn_latency
        
        # TP communication after attention
        tp_comm1_latency = self.get_latency_fwd_per_tp_comm(
            batch_size, seq_len, self.dtype_config.activation_dtype_bytes)
        breakdown['tp_comm1'] = tp_comm1_latency
        
        # Layernorm 2
        layernorm2_latency = self.get_latency_fwd_per_layernorm(batch_size, seq_len, layernorm_dtype_bytes)
        breakdown['layernorm2'] = layernorm2_latency
        
        # MLP
        mlp_latency = self.get_latency_fwd_per_layer_mlp(
            batch_size, seq_len, is_inference, activation_recomputation)
        breakdown['mlp'] = mlp_latency
        
        # TP communication after MLP
        tp_comm2_latency = self.get_latency_fwd_per_tp_comm(
            batch_size, seq_len, self.dtype_config.activation_dtype_bytes)
        breakdown['tp_comm2'] = tp_comm2_latency
        
        total_latency = (layernorm1_latency + attn_latency + tp_comm1_latency +
                        layernorm2_latency + mlp_latency + tp_comm2_latency)
        
        return total_latency, breakdown

    def get_latency_fwd_input_embedding(self, batch_size: int, seq_len: int,
        dtype_bytes: int=BYTES_FP32) ->float:
        """Get the latency for the forward pass of the input embedding layer, given the
        batch size, sequence length, and data type of the embedding weight.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            dtype_bytes (int, optional): number of bytes in the data type for the embedding weight. Defaults to FP32.

        Returns:
            float: the latency in seconds for the forward pass of the input embedding layer
        """
        """TODO: Implement this function"""
        # Embedding is typically a lookup operation, memory bound
        hidden_size = self.model_config.hidden_size
        activation_memory = batch_size * seq_len * hidden_size * dtype_bytes
        hbm_bandwidth = self.get_gpu_hbm_bandwidth()
        return activation_memory / (hbm_bandwidth * 1e9)

    def get_latency_fwd_output_embedding_loss(self, batch_size: int,
        seq_len: int) ->float:
        """Get the latency for the forward pass of the output embedding layer (computing the logits). The operation is compute bound. With tensor parallelism size > 1, an allgather communicates `batch_size * seq_len` elements, which is ignored here. Refer to https://arxiv.org/abs/1909.08053 for more details.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length

        Returns:
            float: the latency in seconds for the forward pass of the output embedding layer
        """
        """TODO: Implement this function"""
        hidden_size = self.model_config.hidden_size
        vocab_size = self.model_config.vocab_size
        
        # Output projection: batch_size * seq_len * hidden_size * vocab_size * 2
        flops = batch_size * seq_len * hidden_size * vocab_size * 2
        tflops_per_gpu = self.get_TFLOPS_per_gpu()
        
        return flops / (tflops_per_gpu * 1e12)

    def get_latency_fwd(self, batch_size: int, seq_len: int, is_inference:
        bool=True, activation_recomputation: ActivationRecomputation=
        ActivationRecomputation.NONE, layernorm_dtype_bytes: int=BYTES_FP32,
        breakdown_prefix: str='', ds_zero: DSZeRO=DSZeRO.NONE) ->tuple:
        """Get the latency for the forward pass of the transformer, given the batch
        size, sequence length, and whether it is inference or not, the activation
        recomputation strategy, and the number of bytes in the data type for the
        layernorm activations.

        Args:
            batch_size (int): batch size
            seq_len (int): sequence length
            is_inference (bool, optional): whether it is inference or not. Defaults to True.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.
            layernorm_dtype_bytes (int, optional): number of bytes in the data type for the layernorm activations. Defaults to BYTES_FP32. Often has to be FP32 in training to maintain model accuracy.
            breakdown_prefix (str, optional): prefix for the breakdown dict keys. Defaults to "".
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled).
        Returns:
            tuple: a tuple of the latency in seconds for the forward pass of the transformer and its breakdown dict
        """
        """TODO: Implement this function"""
        breakdown = {}
        
        # Input embedding
        embedding_latency = self.get_latency_fwd_input_embedding(
            batch_size, seq_len, self.dtype_config.weight_dtype_bytes)
        breakdown[f'{breakdown_prefix}input_embedding'] = embedding_latency
        
        # Transformer layers
        num_layers = self.model_config.num_layers
        layer_latency, layer_breakdown = self.get_latency_fwd_per_layer(
            batch_size, seq_len, is_inference, activation_recomputation,
            layernorm_dtype_bytes, ds_zero)
        
        for key, value in layer_breakdown.items():
            breakdown[f'{breakdown_prefix}layer_{key}'] = value
        
        total_layer_latency = layer_latency * num_layers
        breakdown[f'{breakdown_prefix}total_layers'] = total_layer_latency
        
        # Output embedding
        output_latency = self.get_latency_fwd_output_embedding_loss(batch_size, seq_len)
        breakdown[f'{breakdown_prefix}output_embedding'] = output_latency
        
        total_latency = embedding_latency + total_layer_latency + output_latency
        
        return total_latency, breakdown

    def get_latency_weight_update(self):
        """TODO: Implement this function"""
        return 0.0

    def print_config(self, name='Training Configs') ->None:
        """TODO: Implement this function"""
        print(f"{name}:")
        print(f"  Model: {self.model_config}")
        print(f"  GPU: {self.gpu_config}")
        print(f"  Dtype: {self.dtype_config}")
        print(f"  Parallelism: {self.parallelism_config}")
        print(f"  FLOPs efficiency: {self.flops_efficiency}")
        print(f"  HBM memory efficiency: {self.hbm_memory_efficiency}")

    def get_configs_desc(self) ->str:
        """TODO: Implement this function"""
        return (f"model={self.model_config.model_name}, "
                f"gpu={self.gpu_config.gpu_name}, "
                f"dtype={self.dtype_config.name}, "
                f"tp={self.parallelism_config.tp_size}, "
                f"pp={self.parallelism_config.pp_size}, "
                f"dp={self.parallelism_config.dp_size}")

    def get_readable_summary_dict(self, summary_dict: dict, title='Summary'
        ) ->str:
        """TODO: Implement this function"""
        lines = [title, "=" * len(title), ""]
        for key, value in summary_dict.items():
            if isinstance(value, float):
                lines.append(f"{key}: {value:.6f}")
            else:
                lines.append(f"{key}: {value}")
        return "\n".join(lines)

    def output_summary_dict(self, summary_dict: dict, output_dir: str,
        print_human_readable: bool=True, output_file_prefix: str='',
        output_file_suffix: str=''):
        """TODO: Implement this function"""
        if print_human_readable:
            print(self.get_readable_summary_dict(summary_dict))
        
        if output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(
                output_dir, 
                f"{output_file_prefix}summary{output_file_suffix}.json"
            )
            with open(output_file, 'w') as f:
                json.dump(summary_dict, f, indent=4)

    def inference(self, batch_size_per_gpu: int=1, seq_len: int=512,
        num_tokens_to_generate: int=32, use_kv_cache: bool=True, ds_zero:
        DSZeRO=DSZeRO.NONE, layernorm_dtype_bytes: int=BYTES_FP16,
        kv_cache_dtype_bytes: int=None, cost_per_gpu_hour: float=None,
        output_dir: str=None, output_file_prefix: str='',
        output_file_suffix: str='') ->dict:
        """Inference analysis given the configs and inputs.

        Args:
            batch_size_per_gpu (int, optional): batch size per gpu. Defaults to 1.
            seq_len (int, optional): number of input tokens. Defaults to 512.
            num_tokens_to_generate (int, optional): number of tokens to generate for generative models. Defaults to 32.
            use_kv_cache (bool, optional): whether to use kv_cache. Defaults to True.
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled).
            layernorm_dtype_bytes (int, optional): number of bytes in the data type for the layernorm activations. Defaults to BYTES_FP32. Often has to be at least FP16 in inference to maintain model accuracy.
            kv_cache_dtype_bytes (int, optional): number of bytes in the data type for the kv_cache. Defaults to None. Often has to be at least FP16 in inference to maintain model accuracy.
            cost_per_gpu_hour (float, optional): dollar cost per GPU hour. Defaults to None.
            output_dir (str, optional): if set to a directory path, write the return summary dict out to the directory with the setup. Defaults to None.
            output_dir (str, optional): if set to a directory path, write the return summary dict out to the directory with the setup. Defaults to None.

        Returns:
            dict: a summary dict of the training analysis
        """
        """TODO: Implement this function"""
        summary_dict = {}
        
        # Model info
        summary_dict['model_name'] = self.model_config.model_name
        summary_dict['num_params_total'] = self.get_num_params_total()
        summary_dict['num_params_active'] = self.get_num_active_params_total()
        
        # Weight memory
        num_layers = self.model_config.num_layers
        weight_memory = num_layers * self.get_weight_memory_per_layer(ds_zero=ds_zero)
        weight_memory += self.get_memory_embedding(ds_zero=ds_zero)
        weight_memory += self.get_weight_memory_last_layernorm(ds_zero=ds_zero)
        summary_dict['weight_memory_gb'] = weight_memory / (1024 ** 3)
        
        # KV cache memory
        if use_kv_cache:
            kv_cache_memory = num_layers * self.get_memory_kv_cache_per_layer(
                batch_size_per_gpu, seq_len + num_tokens_to_generate, kv_cache_dtype_bytes)
            summary_dict['kv_cache_memory_gb'] = kv_cache_memory / (1024 ** 3)
        else:
            summary_dict['kv_cache_memory_gb'] = 0
        
        # Activation memory
        activation_memory = self.get_activation_memory_per_layer(
            batch_size_per_gpu, seq_len, is_inference=True, 
            layernorm_dtype_bytes=layernorm_dtype_bytes)
        summary_dict['activation_memory_per_layer_gb'] = activation_memory / (1024 ** 3)
        
        # Latency for input processing
        latency_input, _ = self.get_latency_fwd(
            batch_size_per_gpu, seq_len, is_inference=True,
            layernorm_dtype_bytes=layernorm_dtype_bytes, ds_zero=ds_zero)
        summary_dict['latency_input_seconds'] = latency_input
        
        # Latency for token generation
        if num_tokens_to_generate > 0:
            latency_per_token, _ = self.get_latency_fwd(
                batch_size_per_gpu, 1, is_inference=True,
                layernorm_dtype_bytes=layernorm_dtype_bytes, ds_zero=ds_zero)
            latency_generate = latency_per_token * num_tokens_to_generate
            summary_dict['latency_per_token_seconds'] = latency_per_token
            summary_dict['latency_generate_seconds'] = latency_generate
            summary_dict['total_latency_seconds'] = latency_input + latency_generate
        else:
            summary_dict['total_latency_seconds'] = latency_input
        
        # Throughput
        summary_dict['throughput_tokens_per_second'] = (
            batch_size_per_gpu * (seq_len + num_tokens_to_generate) / 
            summary_dict['total_latency_seconds'])
        
        # Cost
        if cost_per_gpu_hour is not None:
            num_gpus = self.parallelism_config.dp_size * self.parallelism_config.tp_size * self.parallelism_config.pp_size
            summary_dict['cost_per_1k_tokens'] = (
                cost_per_gpu_hour * num_gpus * summary_dict['total_latency_seconds'] / 3600 * 1000 /
                (batch_size_per_gpu * (seq_len + num_tokens_to_generate)))
        
        self.output_summary_dict(summary_dict, output_dir, True, output_file_prefix, output_file_suffix)
        
        return summary_dict

    def config_batch_size_and_gradient_accumulation_steps(self,
        max_batch_size_per_gpu: int, batch_size_per_gpu: int=None,
        gradient_accumulation_steps: int=None, global_batch_size: int=None
        ) ->tuple:
        """Configure batch_size_per_gpu, gradient_accumulation_steps and
        global_batch_size (effective batch size). If none is given, find a
        maximum batch_size_per_gpu while satisfying the constraint `global_batch_size ==
        batch_size_per_gpu * gradient_accumulation_steps * dp_size`.

        Args:
            max_batch_size_per_gpu (int): the max batch size per gpu before OOM
            batch_size_per_gpu (int, optional): batch size per GPU. Defaults to None.
            gradient_accumulation_steps (int, optional): gradient accumulation steps. Defaults to None.
            global_batch_size (int, optional): global batch size (effective batch size). Defaults to None.

        Returns:
            tuple: (batch_size_per_gpu, gradient_accumulation_steps, global_batch_size)
        """
        """TODO: Implement this function"""
        dp_size = self.parallelism_config.dp_size
        
        if batch_size_per_gpu is not None and gradient_accumulation_steps is not None:
            global_batch_size = batch_size_per_gpu * gradient_accumulation_steps * dp_size
            return batch_size_per_gpu, gradient_accumulation_steps, global_batch_size
        
        if global_batch_size is not None:
            if batch_size_per_gpu is not None:
                gradient_accumulation_steps = global_batch_size // (batch_size_per_gpu * dp_size)
                return batch_size_per_gpu, gradient_accumulation_steps, global_batch_size
            elif gradient_accumulation_steps is not None:
                batch_size_per_gpu = global_batch_size // (gradient_accumulation_steps * dp_size)
                return batch_size_per_gpu, gradient_accumulation_steps, global_batch_size
            else:
                # Find max batch_size_per_gpu
                batch_size_per_gpu = max_batch_size_per_gpu
                gradient_accumulation_steps = global_batch_size // (batch_size_per_gpu * dp_size)
                if gradient_accumulation_steps < 1:
                    gradient_accumulation_steps = 1
                    batch_size_per_gpu = global_batch_size // (gradient_accumulation_steps * dp_size)
                return batch_size_per_gpu, gradient_accumulation_steps, global_batch_size
        
        # Default: use max batch size
        return max_batch_size_per_gpu, 1, max_batch_size_per_gpu * dp_size

    def training(self, batch_size_per_gpu: int=None,
        gradient_accumulation_steps: int=None, global_batch_size: int=None,
        seq_len: int=None, total_num_tokens: int=None,
        activation_recomputation: ActivationRecomputation=
        ActivationRecomputation.NONE, ds_zero: DSZeRO=DSZeRO.NONE,
        fwd_prefetch: bool=True, bwd_prefetch: bool=True,
        layernorm_dtype_bytes: int=BYTES_FP32, master_weights_dtype_bytes:
        int=BYTES_FP32, other_op_bytes: int=None, flash_attn: bool=True,
        softmax_dropout: bool=False, mlp_activation_quant_bits: int=None,
        mlp_1linear_quant_bits: int=None, mlp_gelu_input_quant_bits: int=
        None, mlp_2linear_quant_bits: int=None, mlp_recompute_gelu: bool=
        False, output_dir: str=None, output_file_prefix: str='',
        output_file_suffix: str='') ->dict:
        """Training analysis given the configs and inputs.

        Args:
            batch_size_per_gpu (int, optional): batch size per gpu (micro batch size). Defaults to None.
            gradient_accumulation_steps (int, optional): gradient accumulation steps. Defaults to None.
            global_batch_size (int, optional): global batch size. Defaults to None.
            seq_len (int, optional): sequence length. Defaults to None.
            total_num_tokens (int, optional): total number of tokens used for training. Defaults to None.
            activation_recomputation (ActivationRecomputation, optional): activation recomputation strategy. Defaults to ActivationRecomputation.NONE.
            ds_zero (DSZeRO, optional): which DeepSpeed ZeRO stage to use. Defaults to DSZeRO.NONE (disabled).
            layernorm_dtype_bytes (int, optional): number of bytes in the data type for the layernorm activations. Defaults to BYTES_FP32. Often has to be FP32 in training to maintain model accuracy.
            master_weights_dtype_bytes (int): the number of bytes in the data type for the optimizer master weights. Defaults to BYTES_FP32.
            other_op_bytes (int, optional): the number of bytes in the optimizer state. Defaults to None, which assumes using Adam optimizer.
            flash_attn (bool, optional): whether to use Flash Attention. Defaults to True.
            softmax_dropout (bool, optional): whether to apply dropout after softmax. Defaults to False.
            mlp_activation_quant_bits (int, optional): number of bits to quantize MLP activations; if set, override the values for mlp_1linear_quant_bits, mlp_gelu_input_quant_bits and mlp_2linear_quant_bits. Defaults to None.
            mlp_1linear_quant_bits (int, optional): number of bits to quantize the input activations of the first linear layer. Defaults to None.
            mlp_gelu_input_quant_bits (int, optional): number of bits to quantize the GELU input activations. Defaults to None.
            mlp_2linear_quant_bits (int, optional): number of bits to quantize the input activations of the second linear layer. Defaults to None.
            mlp_recompute_gelu (bool, optional): whether to recompute the gelu activation in the MLP backward pass. Defaults to False.
            output_dir (str, optional): if set to a directory path, write the return summary dict out to the directory with the setup. Defaults to None.

        Returns:
            dict: a summary dict of the training analysis
        )
        """
        """TODO: Implement this function"""
        summary_dict = {}
        
        # Configure batch size
        if batch_size_per_gpu is None and global_batch_size is None and total_num_tokens is None:
            # Default: find max batch size
            max_memory = self.gpu_config.memory_gb * 1024 ** 3
            # Estimate memory per layer
            weight_mem = self.get_weight_memory_per_layer(ds_zero=ds_zero)
            opt_mem, _ = self.get_memory_optimizer_state_and_gradient_per_layer(
                master_weights_dtype_bytes, other_op_bytes, ds_zero)
            act_mem = self.get_activation_memory_per_layer(
                1, seq_len or 512, is_inference=False, 
                activation_recomputation=activation_recomputation,
                layernorm_dtype_bytes=layernorm_dtype_bytes)
            mem_per_layer = weight_mem + opt_mem + act_mem
            num_layers = self.model_config.num_layers
            max_batch_size = int((max_memory - num_layers * mem_per_layer) / (num_layers * mem_per_layer))
            max_batch_size = max(1, max_batch_size)
            batch_size_per_gpu, gradient_accumulation_steps, global_batch_size = (
                self.config_batch_size_and_gradient_accumulation_steps(max_batch_size))
        elif total_num_tokens is not None:
            # Calculate based on total tokens
            if seq_len is None:
                seq_len = 2048  # Default
            tokens_per_batch = (batch_size_per_gpu or 1) * (gradient_accumulation_steps or 1) * seq_len
            steps_per_epoch = total_num_tokens // tokens_per_batch
            summary_dict['steps_per_epoch'] = steps_per_epoch
        else:
            batch_size_per_gpu, gradient_accumulation_steps, global_batch_size = (
                self.config_batch_size_and_gradient_accumulation_steps(
                    32, batch_size_per_gpu, gradient_accumulation_steps, global_batch_size))
        
        if seq_len is None:
            seq_len = 2048
        
        summary_dict['batch_size_per_gpu'] = batch_size_per_gpu
        summary_dict['gradient_accumulation_steps'] = gradient_accumulation_steps
        summary_dict['global_batch_size'] = global_batch_size
        summary_dict['seq_len'] = seq_len
        
        # Model info
        summary_dict['model_name'] = self.model_config.model_name
        summary_dict['num_params_total'] = self.get_num_params_total()
        summary_dict['num_params_active'] = self.get_num_active_params_total()
        
        # Memory calculation
        num_layers = self.model_config.num_layers
        
        # Weight memory
        weight_memory = num_layers * self.get_weight_memory_per_layer(ds_zero=ds_zero)
        weight_memory += self.get_memory_embedding(ds_zero=ds_zero)
        weight_memory += self.get_weight_memory_last_layernorm(ds_zero=ds_zero)
        summary_dict['weight_memory_gb'] = weight_memory / (1024 ** 3)
        
        # Optimizer state and gradient memory
        opt_grad_memory = num_layers * self.get_memory_optimizer_state_and_gradient_per_layer(
            master_weights_dtype_bytes, other_op_bytes, ds_zero)[0]
        opt_grad_memory += self.get_memory_optimizer_state_and_gradient_embedding(
            master_weights_dtype_bytes, other_op_bytes, ds_zero)[0]
        opt_grad_memory += self.get_memory_optimizer_state_and_gradient_last_layernorm(
            master_weights_dtype_bytes, other_op_bytes, ds_zero)[0]
        summary_dict['optimizer_state_memory_gb'] = opt_grad_memory / (1024 ** 3)
        
        # Activation memory
        act_memory = num_layers * self.get_activation_memory_per_layer(
            batch_size_per_gpu, seq_len, is_inference=False,
            activation_recomputation=activation_recomputation,
            layernorm_dtype_bytes=layernorm_dtype_bytes, flash_attn=flash_attn)
        summary_dict['activation_memory_per_layer_gb'] = act_memory / (1024 ** 3)
        
        # Total memory
        total_memory = weight_memory + opt_grad_memory + act_memory
        summary_dict['total_memory_gb'] = total_memory / (1024 ** 3)
        
        # Latency
        fwd_latency, _ = self.get_latency_fwd(
            batch_size_per_gpu, seq_len, is_inference=False,
            activation_recomputation=activation_recomputation,
            layernorm_dtype_bytes=layernorm_dtype_bytes, ds_zero=ds_zero)
        
        bwd_latency = fwd_latency * 2  # Approximate
        total_latency = fwd_latency + bwd_latency
        
        summary_dict['forward_latency_seconds'] = fwd_latency
        summary_dict['backward_latency_seconds'] = bwd_latency
        summary_dict['total_latency_seconds'] = total_latency
        
        # Throughput
        tokens_per_step = batch_size_per_gpu * gradient_accumulation_steps * seq_len
        summary_dict['tokens_per_second'] = tokens_per_step / total_latency
        
        # FLOPs
        fwd_flops = self.get_num_flops_fwd_total(batch_size_per_gpu, seq_len)
        bwd_flops = self.get_num_flops_bwd_total(batch_size_per_gpu, seq_len)
        summary_dict['tflops_per_gpu'] = (fwd_flops + bwd_flops) / total_latency / 1e12
        
        self.output_summary_dict(summary_dict, output_dir, True, output_file_prefix, output_file_suffix)
        
        return summary_dict


def infer(
    model_name="facebook_opt-1.3b",
    gpu_name="a100-sxm-40gb",
    dtype_name="w16a16e16",
    log_level="INFO",
    batch_size_per_gpu=1,
    ds_zero: int = 0,
    dp_size: int = 1,
    tp_size: int = 1,
    pp_size: int = 1,
    sp_size: int = None,
    seq_len=512,
    num_tokens_to_generate=32,
    use_kv_cache: bool = True,
    layernorm_dtype_bytes: int = BYTES_FP16,
    kv_cache_dtype_bytes: int = None,
    achieved_tflops: float = None,
    achieved_memory_bandwidth_GBs: float = None,
    flops_efficiency: float = None,
    hbm_memory_efficiency: float = None,
    intra_node_memory_efficiency=INTRA_NODE_MEMORY_EFFICIENCY,
    inter_node_memory_efficiency=INTER_NODE_MEMORY_EFFICIENCY,
    cost_per_gpu_hour: float = None,
    output_dir: str = None,
    output_file_prefix: str = "",
    output_file_suffix: str = "",
) -> dict:
    """_summary_

    Args:
        model_name (str, optional): model name to query the pre-defined `model_configs` dict, or model config json file path, if not found, query Hugging Face to construct ModelConfig. Defaults to "facebook_opt-1.3b".
        gpu_name (str, optional): gpu name to query the pre-defined `gpu_configs` dict. Defaults to "a100-sxm-40gb".
        dtype_name (str, optional): data type name to pre-defined `dtype_configs` dict. Defaults to "w16a16e16".
        log_level (str, optional): logging level. Defaults to "INFO".
        batch_size_per_gpu (int, optional): batch size per GPU. Defaults to 1.
        ds_zero (int, optional): which DeepSpeed ZeRO stage to use. See `DSZeRO`. Defaults to 0.
        dp_size (int, optional): data parallelism size. Defaults to None.
        tp_size (int, optional): tensor parallelism size. Defaults to 1.
        pp_size (int, optional): pipeline parallelism size. Defaults to 1.
        sp_size (int, optional): sequence parallelism size. Defaults to tp_size.
        seq_len (int, optional): input sequence length. Defaults to 512.
        num_tokens_to_generate (int, optional): number of tokens to generate for generative models. Defaults to 32.
        use_kv_cache (bool, optional): whether to use kv cache. Defaults to True.
        layernorm_dtype_bytes (int, optional): number of bytes in the data type for the layernorm activations. Defaults to BYTES_FP32. Often has to be at least FP16 in inference to maintain model accuracy.
        kv_cache_dtype_bytes (int, optional): number of bytes in the data type for the kv_cache. Defaults to None. Often has to be at least FP16 in inference to maintain model accuracy.
        achieved_tflops (float, optional): achieved TFLOPS per GPU. If specified, will override the flops_efficiency passed in. Defaults to None.
        achieved_memory_bandwidth_GBs (float, optional): achieved GPU memory bandwidth in GB/s. If specified, will override the hbm_memory_efficiency passed in. Defaults to None.
        flops_efficiency (float, optional): flops efficiency, ranging from 0 to 1. Defaults to None.
        hbm_memory_efficiency (float, optional): GPU HBM memory efficiency, ranging from 0 to 1. Defaults to HBM_MEMORY_EFFICIENCY.
        intra_node_memory_efficiency (float, optional):  intra-node memory efficiency, ranging from 0 to 1. Defaults to INTRA_NODE_MEMORY_EFFICIENCY.
        inter_node_memory_efficiency (float, optional):  inter-node memory efficiency, ranging from 0 to 1. Defaults to INTER_NODE_MEMORY_EFFICIENCY.
        cost_per_gpu_hour (float, optional): dollar cost per GPU hour. Defaults to None.
        output_dir (str, optional): if set to a directory path, write the return summary dict out to the directory with the setup. Defaults to None.. Defaults to None.
        output_file_prefix (str, optional): prefix of the output file. Defaults to "".
        output_file_suffix (str, optional): suffix of the output file. Defaults to "".

    Returns:
        dict: a summary dictionary of the inference analysis
    """

    model_config = get_model_config_by_name(model_name)
    gpu_config = get_gpu_config_by_name(gpu_name)
    dtype_config = get_dtype_config_by_name(dtype_name)
    parallel_config = ParallelismConfig(
        tp_size=tp_size,
        pp_size=pp_size,
        sp_size=sp_size if sp_size else tp_size,
        dp_size=dp_size)

    logger.setLevel(logging.getLevelName(log_level))

    analysis = LLMAnalysis(
        model_config,
        gpu_config,
        dtype_config,
        parallel_config,
        achieved_tflops=achieved_tflops,
        achieved_memory_bandwidth_GBs=achieved_memory_bandwidth_GBs,
        flops_efficiency=flops_efficiency,
        hbm_memory_efficiency=hbm_memory_efficiency,
        intra_node_memory_efficiency=intra_node_memory_efficiency,
        inter_node_memory_efficiency=inter_node_memory_efficiency,
    )

    if analysis.hbm_memory_efficiency > 0.8:
        logger.warning(
            "Note that benchmarks show closer to 0.6-0.7 hbm_memory_efficiency in inference workloads"
        )

    summary_dict = analysis.inference(
        batch_size_per_gpu=batch_size_per_gpu,
        seq_len=seq_len,
        num_tokens_to_generate=num_tokens_to_generate,
        use_kv_cache=use_kv_cache,
        ds_zero=DSZeRO(ds_zero),
        layernorm_dtype_bytes=layernorm_dtype_bytes,
        kv_cache_dtype_bytes=kv_cache_dtype_bytes,
        cost_per_gpu_hour=cost_per_gpu_hour,
        output_dir=output_dir,
        output_file_prefix=output_file_prefix,
        output_file_suffix=output_file_suffix,
    )

    return summary_dict


def train(
    model_name="facebook_opt-1.3b",
    gpu_name="a100-sxm-40gb",
    dtype_name="w16a16e16",
    log_level="INFO",
    batch_size_per_gpu: int = None,
    gradient_accumulation_steps: int = None,
    global_batch_size: int = None,
    seq_len: int = None,
    total_num_tokens: int = None,
    activation_recomputation: int = 0,
    ds_zero: int = 0,
    fwd_prefetch: bool = True,
    bwd_prefetch: bool = True,
    dp_size: int = None,
    tp_size: int = 1,
    pp_size: int = 1,
    sp_size: int = None,
    ep_size: int = 1,
    total_num_gpus: int = None,
    layernorm_dtype_bytes: int = BYTES_FP32,
    master_weights_dtype_bytes: int = BYTES_FP32,
    other_op_bytes: int = None,
    flash_attn: bool = True,
    softmax_dropout: bool = False,
    mlp_activation_quant_bits: int = None,
    mlp_1linear_quant_bits: int = None,
    mlp_gelu_input_quant_bits: int = None,
    mlp_2linear_quant_bits: int = None,
    mlp_recompute_gelu: bool = False,
    achieved_tflops: float = None,
    flops_efficiency: float = None,
    hbm_memory_efficiency: float = HBM_MEMORY_EFFICIENCY,
    intra_node_memory_efficiency=INTRA_NODE_MEMORY_EFFICIENCY,
    inter_node_memory_efficiency=INTER_NODE_MEMORY_EFFICIENCY,
    num_gpus_per_node: int = NUM_GPUS_PER_NODE,
    output_dir: str = None,
    output_file_prefix: str = "",
    output_file_suffix: str = "",
) -> dict:
    """Entry point function of training analysis for the command line interface. This
    uses pre-defined name-to-configuration mapping and common arguments to construct
    LLMAnalysis.

    Args:
        model_name (str, optional): model name to query the pre-defined `model_configs` dict, or model config json file path, if not found, query Hugging Face to construct ModelConfig. Defaults to "facebook_opt-1.3b".
        gpu_name (str, optional): gpu name to query the pre-defined `gpu_configs` dict. Defaults to "a100-sxm-40gb".
        dtype_name (str, optional): data type name to pre-defined `dtype_configs` dict. Defaults to "w16a16e16".
        log_level (str, optional): logging level. Defaults to "INFO".
        batch_size_per_gpu (int, optional): batch size per GPU (micro batch size). Defaults to None.
        gradient_accumulation_steps (int, optional): gradient accumulation steps. Defaults to None.
        global_batch_size (int, optional): global batch size. Defaults to None.
        seq_len (int, optional): sequence length. Defaults to None.
        total_num_tokens (int, optional): total number of tokens used for training. Defaults to None.
        activation_recomputation (int, optional): activation recomputation strategy. See `ActivationRecomputation`. Defaults to 0.
        ds_zero (int, optional): which DeepSpeed ZeRO stage to use. See `DSZeRO`. Defaults to 0.
        dp_size (int, optional): data parallelism size. Defaults to None.
        tp_size (int, optional): tensor parallelism size. Defaults to 1.
        pp_size (int, optional): pipeline parallelism size. Defaults to 1.
        sp_size (int, optional): sequence parallelism size. Defaults to tp_size.
        ep_size (int, optional): expert parallelism size. Defaults to 1.
        total_num_gpus (int, optional): total number of GPUs used for training. Defaults to None.
        layernorm_dtype_bytes (int, optional): number of bytes in the data type for the layernorm activations. Often has to be FP32 in training to maintain model accuracy. Defaults to BYTES_FP32.
        master_weights_dtype_bytes (int): the number of bytes in the data type for the optimizer master weights. Defaults to BYTES_FP32.
        other_op_bytes (int, optional): the number of bytes in the optimizer state. Defaults to None, which assumes using Adam optimizer.
        flash_attn (bool, optional): whether to use Flash Attention. Defaults to True.
        softmax_dropout (bool, optional): whether to apply dropout after softmax. Defaults to False.
        mlp_activation_quant_bits (int, optional): number of bits to quantize MLP activations; if set, override the values for mlp_1linear_quant_bits, mlp_gelu_input_quant_bits and mlp_2linear_quant_bits. Defaults to None.
        mlp_1linear_quant_bits (int, optional): number of bits to quantize the input activations of the first linear layer. Defaults to None.
        mlp_gelu_input_quant_bits (int, optional): number of bits to quantize the GELU input activations. Defaults to None.
        mlp_2linear_quant_bits (int, optional): number of bits to quantize the input activations of the second linear layer. Defaults to None.
        mlp_activation_quant_bits (int, optional): number of bits for the quantized MLP activation. Defaults to None.
        mlp_recompute_gelu (bool, optional): whether to recompute the GELU activation in the MLP backward pass. Defaults to False.
        achieved_tflops (float, optional): achieved TFLOPS per GPU. Defaults to None.
        flops_efficiency (float, optional): flops efficiency, ranging from 0 to 1. Defaults to None.
        hbm_memory_efficiency (float, optional): GPU HBM memory efficiency, ranging from 0 to 1. Defaults to HBM_MEMORY_EFFICIENCY.
        intra_node_memory_efficiency (float, optional):  intra-node memory efficiency, ranging from 0 to 1. Defaults to INTRA_NODE_MEMORY_EFFICIENCY.
        inter_node_memory_efficiency (float, optional):  inter-node memory efficiency, ranging from 0 to 1. Defaults to INTER_NODE_MEMORY_EFFICIENCY.
        num_gpus_per_node (int, optional): number of GPUs per node. Defaults to NUM_GPUS_PER_NODE (8).
        output_dir (str, optional): if set to a directory path, write the return summary dict out to the directory with the setup. Defaults to None.
    Returns:
        dict: a summary dictionary of the training analysis
    """
    logger.setLevel(logging.getLevelName(log_level))

    assert tp_size <= num_gpus_per_node, (
        f"tp_size must be <= {num_gpus_per_node}(num_gpus_per_node), tensor"
        " parallelism requires high communication bandwidth to be efficient"
        " and is best kept within a single node where high bandwidth NVLink"
        " is available.")

    rdp_size = 1
    if total_num_gpus and dp_size:
        assert total_num_gpus % (
            dp_size * tp_size * pp_size
        ) == 0, f"total_num_gpus {total_num_gpus} must be divisible by dp_size * tp_size * pp_size which is {dp_size * tp_size * pp_size}"
        rdp_size = int(total_num_gpus / (dp_size * tp_size * pp_size))
    elif total_num_gpus:
        assert (
            total_num_gpus % (tp_size * pp_size) == 0
        ), f"dp_size is not specified, assuming total_num_gpus = dp_size * tp_size * pp_size, total_num_gpus must be a multiple of tp_size * pp_size"
        dp_size = total_num_gpus // (tp_size * pp_size)
    elif dp_size:
        total_num_gpus = dp_size * tp_size * pp_size
        logger.info(
            f'total_num_gpus is not specified, assuming total_num_gpus = dp_size * tp_size * pp_size'
        )
    else:
        dp_size = 1
        logger.info(
            f'neither dp_size or total_num_gpus is specified, assuming dp_size = 1'
        )
    logger.info(
        f'replicated data parallel process size {rdp_size=}, {dp_size=}, {total_num_gpus=}'
    )
    model_config = get_model_config_by_name(model_name)
    gpu_config = get_gpu_config_by_name(gpu_name)
    dtype_config = get_dtype_config_by_name(dtype_name)
    # if model_config.moe_num_experts == 1:
    # ep_size = 1
    parallel_config = ParallelismConfig(
        tp_size=tp_size,
        pp_size=pp_size,
        dp_size=dp_size,
        rdp_size=rdp_size,
        sp_size=sp_size if sp_size else tp_size,
        ep_size=ep_size)

    analysis = LLMAnalysis(
        model_config,
        gpu_config,
        dtype_config,
        parallel_config,
        hbm_memory_efficiency=hbm_memory_efficiency,
        intra_node_memory_efficiency=intra_node_memory_efficiency,
        inter_node_memory_efficiency=inter_node_memory_efficiency,
        achieved_tflops=achieved_tflops,
        flops_efficiency=flops_efficiency,
    )

    summary_dict = analysis.training(
        batch_size_per_gpu=batch_size_per_gpu,
        gradient_accumulation_steps=gradient_accumulation_steps,
        global_batch_size=global_batch_size,
        seq_len=seq_len,
        total_num_tokens=total_num_tokens,
        activation_recomputation=ActivationRecomputation(
            activation_recomputation),
        ds_zero=DSZeRO(ds_zero),
        fwd_prefetch=fwd_prefetch,
        bwd_prefetch=bwd_prefetch,
        layernorm_dtype_bytes=layernorm_dtype_bytes,
        master_weights_dtype_bytes=master_weights_dtype_bytes,
        other_op_bytes=other_op_bytes,
        flash_attn=flash_attn,
        softmax_dropout=softmax_dropout,
        mlp_activation_quant_bits=mlp_activation_quant_bits,
        mlp_1linear_quant_bits=mlp_1linear_quant_bits,
        mlp_gelu_input_quant_bits=mlp_gelu_input_quant_bits,
        mlp_2linear_quant_bits=mlp_2linear_quant_bits,
        mlp_recompute_gelu=mlp_recompute_gelu,
        output_dir=output_dir,
        output_file_prefix=output_file_prefix,
        output_file_suffix=output_file_suffix,
    )

    return summary_dict


if __name__ == "__main__":
    fire.Fire(serialize=lambda x: json.dumps(x, indent=4))
