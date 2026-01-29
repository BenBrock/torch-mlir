# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# RUN: %PYTHON %s | FileCheck %s

import os
import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor, DeviceMesh, Shard

from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType


class AddModule(torch.nn.Module):
    def forward(self, x):
        return x + x


# Initialize a single-process distributed environment for DTensor.
if not dist.is_initialized():
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group("gloo", rank=0, world_size=1)

mesh = DeviceMesh("cpu", [0])
local = torch.randn(4, 2)
sharded = DTensor.from_local(local, mesh, [Shard(0)])

mlir_module = fx.export_and_import(
    AddModule(),
    sharded,
    output_type=OutputType.RAW,
)

print(mlir_module)

# CHECK: torch.shard %{{.*}} mesh = array<i64: 1> split_axes = [array<i64: 0>, array<i64>] annotate_for_users
# CHECK: "torch.aten.add.Tensor"
# CHECK: torch.shard %{{.*}} mesh = array<i64: 1> split_axes = [array<i64: 0>, array<i64>]

if dist.is_initialized():
    dist.destroy_process_group()
