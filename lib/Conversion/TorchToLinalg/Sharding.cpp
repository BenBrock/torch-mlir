//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "PopulatePatterns.h"

#include "mlir/Dialect/Shard/IR/ShardDialect.h"
#include "mlir/Dialect/Shard/IR/ShardOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "llvm/ADT/SmallVector.h"
#include <limits>

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;

namespace {

static FlatSymbolRefAttr
getOrCreateGridSymbol(ModuleOp module, DenseI64ArrayAttr meshShapeAttr,
                      PatternRewriter &rewriter) {
  ArrayRef<int64_t> meshShape = meshShapeAttr.asArrayRef();
  for (auto grid : module.getOps<shard::GridOp>()) {
    if (grid.getShape() == meshShape)
      return FlatSymbolRefAttr::get(grid.getSymNameAttr());
  }

  SymbolTable symbolTable(module);
  std::string baseName = "torch_shard_grid";
  std::string name = baseName;
  int64_t suffix = 0;
  while (symbolTable.lookup(name)) {
    ++suffix;
    name = baseName + "_" + std::to_string(suffix);
  }

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  auto gridOp =
      rewriter.create<shard::GridOp>(rewriter.getUnknownLoc(), name,
                                     meshShapeAttr);
  symbolTable.insert(gridOp);
  return FlatSymbolRefAttr::get(gridOp.getSymNameAttr());
}

class ConvertTorchShardOp : public OpConversionPattern<Torch::ShardOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::ShardOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        dyn_cast<RankedTensorType>(typeConverter->convertType(op.getType()));
    if (!resultType)
      return rewriter.notifyMatchFailure(op,
                                         "expected ranked builtin tensor type");

    ModuleOp module = op->getParentOfType<ModuleOp>();
    if (!module)
      return rewriter.notifyMatchFailure(op, "missing parent module");

    FlatSymbolRefAttr gridRef = getOrCreateGridSymbol(
        module, op.getMeshShapeAttr(), rewriter);

    ArrayAttr splitAxesAttr = op.getSplitAxesAttr();
    SmallVector<shard::GridAxesAttr> splitAxes;
    splitAxes.reserve(splitAxesAttr.size());
    for (Attribute attr : splitAxesAttr) {
      auto axesAttr = dyn_cast<DenseI64ArrayAttr>(attr);
      if (!axesAttr)
        return rewriter.notifyMatchFailure(
            op, "split_axes must contain dense i64 arrays");
      SmallVector<int16_t> axes;
      for (int64_t axis : axesAttr.asArrayRef()) {
        if (axis < std::numeric_limits<int16_t>::min() ||
            axis > std::numeric_limits<int16_t>::max()) {
          return rewriter.notifyMatchFailure(
              op, "mesh axis out of range for i16");
        }
        axes.push_back(static_cast<int16_t>(axis));
      }
      splitAxes.push_back(shard::GridAxesAttr::get(op.getContext(), axes));
    }

    auto sharding = shard::Sharding::get(gridRef, splitAxes);
    auto shardingOp = rewriter.create<shard::ShardingOp>(op.getLoc(), sharding);
    auto shardOp = rewriter.create<shard::ShardOp>(
        op.getLoc(), resultType, adaptor.getInput(), shardingOp.getResult());
    if (op.getAnnotateForUsersAttr())
      shardOp->setAttr("annotate_for_users", op.getAnnotateForUsersAttr());

    rewriter.replaceOp(op, shardOp.getResult());
    return success();
  }
};

} // namespace

void mlir::torch::torch_to_linalg::populateShardingPatternsAndLegality(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    ConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  target.addIllegalOp<Torch::ShardOp>();
  target.addLegalDialect<shard::ShardDialect>();
  patterns.add<ConvertTorchShardOp>(typeConverter, context);
}
