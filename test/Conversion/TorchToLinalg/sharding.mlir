// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file | FileCheck %s

// CHECK: shard.grid @torch_shard_grid{{(_[0-9]+)?}}(shape = 1)
// CHECK-LABEL: func.func @shard_basic
// CHECK: %[[INPUT:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[4,2],f32> -> tensor<4x2xf32>
// CHECK: %[[SHARDING:.*]] = shard.sharding @torch_shard_grid{{(_[0-9]+)?}} split_axes = #shard<axisarray[[0], []]> : !shard.sharding
// CHECK: %[[SHARDED:.*]] = shard.shard %[[INPUT]] to %[[SHARDING]] : tensor<4x2xf32>
// CHECK: %[[RESULT:.*]] = torch_c.from_builtin_tensor %[[SHARDED]] : tensor<4x2xf32> -> !torch.vtensor<[4,2],f32>
// CHECK: return %[[RESULT]] : !torch.vtensor<[4,2],f32>
func.func @shard_basic(%arg0: !torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,2],f32> {
  %0 = "torch.shard"(%arg0) {mesh_shape = array<i64: 1>, split_axes = [array<i64: 0>, array<i64>]} : (!torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,2],f32>
  return %0 : !torch.vtensor<[4,2],f32>
}
