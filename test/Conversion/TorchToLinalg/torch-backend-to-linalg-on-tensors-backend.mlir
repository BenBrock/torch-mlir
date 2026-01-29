// RUN: torch-mlir-opt <%s -pass-pipeline='builtin.module(torch-backend-to-linalg-on-tensors-backend-pipeline)'  -split-input-file -verify-diagnostics | FileCheck %s

// RUN: torch-mlir-opt <%s -pass-pipeline='builtin.module(torch-backend-to-linalg-on-tensors-backend-pipeline{allow-non-finites=false})'  -split-input-file -verify-diagnostics | FileCheck %s -check-prefix=UNSUPPORTED-NON-FINITES

// -----
// COM: this test only locks down that allow-non-finites config produces inf/realmax correctly
// CHECK-LABEL: func.func @torch.aten.min.dim$basic
// CHECK: arith.constant 0x7F800000 : f32
// CHECK-NOT: arith.constant 3.40282347E+38 : f32
// UNSUPPORTED-NON-FINITES: arith.constant 3.40282347E+38 : f32
// UNSUPPORTED-NON-FINITES-NOT: arith.constant 0x7F800000 : f32
func.func @torch.aten.min.dim$basic(%arg0: tensor<3x2x3xf32>) -> tensor<3x2x1xf32> {
  %0 = torch_c.from_builtin_tensor %arg0 : tensor<3x2x3xf32> -> !torch.vtensor<[3,2,3],f32>
  %true = torch.constant.bool true
  %int2 = torch.constant.int 2
  %values, %indices = torch.aten.min.dim %0, %int2, %true : !torch.vtensor<[3,2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[3,2,1],f32>, !torch.vtensor<[3,2,1],si64>
  %1 = torch_c.to_builtin_tensor %values : !torch.vtensor<[3,2,1],f32> -> tensor<3x2x1xf32>
  return %1 : tensor<3x2x1xf32>
}

// -----
// COM: this test only locks down that allow-non-finites config produces inf/realmax correctly
// CHECK-LABEL: func.func @torch.aten.max.dim$basic
// CHECK: arith.constant 0xFF800000 : f32
// CHECK-NOT: arith.constant -3.40282347E+38 : f32
// UNSUPPORTED-NON-FINITES: arith.constant -3.40282347E+38 : f32
// UNSUPPORTED-NON-FINITES-NOT: arith.constant 0xFF800000 : f32
func.func @torch.aten.max.dim$basic(%arg0: tensor<3x2x3xf32>) -> tensor<3x2x1xf32> {
  %0 = torch_c.from_builtin_tensor %arg0 : tensor<3x2x3xf32> -> !torch.vtensor<[3,2,3],f32>
  %true = torch.constant.bool true
  %int2 = torch.constant.int 2
  %values, %indices = torch.aten.max.dim %0, %int2, %true : !torch.vtensor<[3,2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[3,2,1],f32>, !torch.vtensor<[3,2,1],si64>
  %1 = torch_c.to_builtin_tensor %values : !torch.vtensor<[3,2,1],f32> -> tensor<3x2x1xf32>
  return %1 : tensor<3x2x1xf32>
}

// -----
// CHECK-LABEL: func.func @torch.shard$pipeline
// CHECK-DAG: shard.grid @torch_shard_grid{{(_[0-9]+)?}}(shape = 1)
// CHECK: %[[VT:.*]] = torch_c.from_builtin_tensor %arg0 : tensor<4x2xf32> -> !torch.vtensor<[4,2],f32>
// CHECK: %[[TO_BUILTIN:.*]] = torch_c.to_builtin_tensor %[[VT]] : !torch.vtensor<[4,2],f32> -> tensor<4x2xf32>
// CHECK: %[[SHARDING:.*]] = shard.sharding @torch_shard_grid{{(_[0-9]+)?}} split_axes = [[0], []] : !shard.sharding
// CHECK: %[[SHARDED:.*]] = shard.shard %[[TO_BUILTIN]] to %[[SHARDING]] : tensor<4x2xf32>
// CHECK: return %[[SHARDED]] : tensor<4x2xf32>
func.func @torch.shard$pipeline(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %0 = torch_c.from_builtin_tensor %arg0 : tensor<4x2xf32> -> !torch.vtensor<[4,2],f32>
  %1 = "torch.shard"(%0) {mesh_shape = array<i64: 1>, split_axes = [array<i64: 0>, array<i64>]} : (!torch.vtensor<[4,2],f32>) -> !torch.vtensor<[4,2],f32>
  %2 = torch_c.to_builtin_tensor %1 : !torch.vtensor<[4,2],f32> -> tensor<4x2xf32>
  return %2 : tensor<4x2xf32>
}
