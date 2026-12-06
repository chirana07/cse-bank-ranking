export function predict(model, symbol, features) {
  if (!Object.hasOwn(model.banks, symbol)) throw new RangeError("Select a bank.");
  const values = model.fields.map((field) => {
    if (field.startsWith("bank_")) return Number(field === "bank_" + symbol);
    const value = features[field];
    const minimum = field === "trailing_rank_60" ? 1 : 0;
    if (!Number.isInteger(value) || value < minimum || value > 5) {
      throw new RangeError("Enter a valid band for " + model.labels[field] + ".");
    }
    return value;
  });
  const linear = values.reduce((sum, value, i) => sum + model.linear.coef[i] * value, model.linear.intercept);
  let leaves = 0;
  for (const tree of model.trees) {
    let leaf = 0;
    tree.splits.forEach(([column, border], depth) => {
      if (values[column] > border) leaf |= 1 << depth;
    });
    leaves += tree.leaves[leaf];
  }
  const tree = model.scale * leaves + model.bias;
  return { score: (1 - model.catboost_weight) * linear + model.catboost_weight * tree, linear, tree };
}
