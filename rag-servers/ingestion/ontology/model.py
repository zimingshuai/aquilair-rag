"""工作区模型索引：把本体平台的工作区模型整理为带引用索引的 ModelIndex。

主要 Input：工作区模型 dict（平台 ``GET /agent/workspace-model`` 响应信封的
``data`` 字段，WorkspaceData 结构）与模型标识 model_id。
主要 Output：带六类元素正向索引（refCode -> 元素 dict）、属性归属索引与六个
反向索引的 :class:`ModelIndex`，以及展示辅助 display / property_display / counts，
供引用完整性校验（ingestion.ontology.validate）与单元化（ingestion.ontology.elements）使用。
"""

# ===========一、协议常量==========
# REF_KEY：全模型统一的稳定引用字段名，所有跨元素引用都以它关联。
REF_KEY = "refCode"
# NAME_KEY：元素展示名称字段名。
NAME_KEY = "name"
# ELEMENT_TYPES：工作区模型的七类元素类型（属性挂属于实体，经 property_by_ref 单独索引）。
ELEMENT_TYPES = ("entity", "property", "relation", "rule", "action", "algorithm", "function")
# INDEXABLE_ELEMENT_TYPES：可入库并参与检索的元素类型（规则、动作、函数）。
INDEXABLE_ELEMENT_TYPES = ("rule", "action", "function")
# SECTION_BY_TYPE：可入库元素类型 -> 工作区模型段名（键集与 INDEXABLE_ELEMENT_TYPES 一致）。
SECTION_BY_TYPE = {"rule": "rules", "action": "actions", "function": "functions"}
# STEP_TYPE_NOTIFICATION / STEP_TYPE_DATA / STEP_TYPE_FUNCTION / STEP_TYPE_ALGORITHM：
# 动作步骤四种类型的协议取值（ActionStep.stepType）。
STEP_TYPE_NOTIFICATION = "notification"
STEP_TYPE_DATA = "data"
STEP_TYPE_FUNCTION = "function"
STEP_TYPE_ALGORITHM = "algorithm"
# STEP_TYPES：动作步骤类型的全集（校验模块以它判定未知步骤类型）。
STEP_TYPES = (STEP_TYPE_NOTIFICATION, STEP_TYPE_DATA, STEP_TYPE_FUNCTION, STEP_TYPE_ALGORITHM)
# MODEL_SECTIONS：工作区模型 dict 的六个元素段名（顺序即校验报告的定位顺序）。
MODEL_SECTIONS = ("entities", "relations", "rules", "actions", "algorithms", "functions")
# MISSING_NAME：名称等展示字段缺失时的统一占位符。
MISSING_NAME = "<缺失>"


# ===========二、结构工具函数==========
def _is_ref_code(value: object) -> bool:
    """判断值是否可作为 refCode 使用（去空白后非空的字符串）。"""
    return isinstance(value, str) and bool(value.strip())


def _display_name(item: dict) -> str:
    """取元素展示名称；name 缺失或去空白后为空时用占位符兜底。"""
    name = item.get(NAME_KEY)
    return name if isinstance(name, str) and name.strip() else MISSING_NAME


def _section_list(data: dict, section: str) -> list[dict]:
    """取模型指定段的元素列表；段缺失或不是 list 时按空列表处理。"""
    items = data.get(section)
    return items if isinstance(items, list) else []


def _index_by_ref(items: list) -> dict[str, dict]:
    """按 refCode 建正向索引：同 refCode 先到先得，重复与缺失交给校验模块报告。"""
    by_ref: dict[str, dict] = {}
    for item in items:
        ref = item.get(REF_KEY) if isinstance(item, dict) else None
        if _is_ref_code(ref) and ref not in by_ref:
            by_ref[ref] = item
    return by_ref


def iter_action_steps(action: dict) -> list[tuple[int, dict]]:
    """按 steps 物理顺序产出 (步骤序号, 步骤 dict)；非 dict 步骤跳过、序号不重排。

    Args:
        action: 动作元素 dict。
    Returns:
        (步骤序号, 步骤) 元组列表；序号从 1 开始，按 steps 列表物理位置编号。
    """
    steps = action.get("steps")
    if not isinstance(steps, list):
        return []
    return [
        (index, step)  # index：步骤在 steps 中的物理序号（从 1 开始）
        for index, step in enumerate(steps, 1)
        if isinstance(step, dict)
    ]


def iter_rule_bindings(rule: dict) -> list[dict]:
    """收集规则的全部动作绑定：ruleConfig.then.actions 与各 branches[].then.actions。

    Args:
        rule: 规则元素 dict。
    Returns:
        动作绑定 dict 列表（先 then 后 branches，按模型内出现顺序）；结构缺失时为空。
    """
    bindings: list[dict] = []
    config = rule.get("ruleConfig") if isinstance(rule, dict) else None
    if not isinstance(config, dict):
        return bindings
    #   1. 单场景执行结果 ruleConfig.then.actions
    then = config.get("then")
    if isinstance(then, dict):
        then_actions = then.get("actions")
        if isinstance(then_actions, list):
            bindings.extend(binding for binding in then_actions if isinstance(binding, dict))
    #   2. 多场景各分支 ruleConfig.branches[].then.actions
    branches = config.get("branches")
    if isinstance(branches, list):
        for branch in branches:
            if not isinstance(branch, dict):
                continue
            branch_then = branch.get("then")
            if isinstance(branch_then, dict):
                branch_actions = branch_then.get("actions")
                if isinstance(branch_actions, list):
                    bindings.extend(binding for binding in branch_actions if isinstance(binding, dict))
    return bindings


# ===========三、模型索引类==========
class ModelIndex:
    """工作区模型的引用索引视图。

    用途：把平台原始工作区模型 dict 整理成可直接查询的索引结构，作为引用
    完整性校验与单元化的统一输入。
    Input:
        data: 工作区模型 dict（WorkspaceData）；data 不是 dict 时各段按空模型
            整理（revision 0、索引为空），原始值仍保留在 ``self.data`` 供校验报错。
        model_id: 本体项目 / 模型标识，用于入库定位。
    Return:
        正向索引（六个 ``*_by_ref`` 字典与 ``property_by_ref``）、反向索引
        （relations_from / relations_to / rules_using_action / actions_using_function /
        actions_using_algorithm / rules_output_property）与展示辅助
        （display / property_display / counts）。
    """

    def __init__(self, data: dict, model_id: str) -> None:
        """构建模型索引：六个段列表、六个正向索引、属性归属与六个反向索引。

        Args:
            data: 原始工作区模型 dict；非 dict 时按空模型处理并保留原值。
            model_id: 模型标识（本体项目标识）。
        Returns:
            None。
        """
        # self.data：原始工作区模型 dict（保留原值，供校验模块检查段完整性）。
        self.data = data
        # self.model_id：模型标识（本体项目标识）。
        self.model_id = model_id
        # safe_data：data 不是 dict 时的空模型替身（缺段问题由校验模块报告）。
        safe_data = data if isinstance(data, dict) else {}
        # self.revision：工作区修订号，缺失时为 0。
        self.revision = int(safe_data.get("workspaceRevision") or 0)
        # 六个元素段列表：缺失或不是 list 的段按空列表处理。
        self.entities: list[dict] = _section_list(safe_data, "entities")
        self.relations: list[dict] = _section_list(safe_data, "relations")
        self.rules: list[dict] = _section_list(safe_data, "rules")
        self.actions: list[dict] = _section_list(safe_data, "actions")
        self.algorithms: list[dict] = _section_list(safe_data, "algorithms")
        self.functions: list[dict] = _section_list(safe_data, "functions")
        # 六类元素正向索引：refCode -> 元素 dict（同 refCode 先到先得）。
        self.entity_by_ref: dict[str, dict] = _index_by_ref(self.entities)
        self.relation_by_ref: dict[str, dict] = _index_by_ref(self.relations)
        self.rule_by_ref: dict[str, dict] = _index_by_ref(self.rules)
        self.action_by_ref: dict[str, dict] = _index_by_ref(self.actions)
        self.algorithm_by_ref: dict[str, dict] = _index_by_ref(self.algorithms)
        self.function_by_ref: dict[str, dict] = _index_by_ref(self.functions)
        # property_by_ref：属性 refCode -> (所属实体 dict, 属性 dict)，先到先得。
        self.property_by_ref: dict[str, tuple[dict, dict]] = {}
        for entity in self.entities:
            if not isinstance(entity, dict):
                continue
            attrs = entity.get("attrs")
            if not isinstance(attrs, list):
                continue
            for prop in attrs:
                if not isinstance(prop, dict):
                    continue
                prop_ref = prop.get(REF_KEY)
                if _is_ref_code(prop_ref) and prop_ref not in self.property_by_ref:
                    self.property_by_ref[prop_ref] = (entity, prop)
        # relations_from / relations_to：实体 refCode -> 以它为源 / 目标的关系列表。
        self.relations_from: dict[str, list[dict]] = {}
        self.relations_to: dict[str, list[dict]] = {}
        for relation in self.relations:
            # 关系自身缺 refCode 时不进入任何索引（由校验模块报告）。
            if not isinstance(relation, dict) or not _is_ref_code(relation.get(REF_KEY)):
                continue
            # source / target：关系的源 / 目标实体 refCode。
            source = relation.get("source")
            target = relation.get("target")
            if _is_ref_code(source):
                self.relations_from.setdefault(source, []).append(relation)
            if _is_ref_code(target):
                self.relations_to.setdefault(target, []).append(relation)
        # rules_using_action：动作 refCode -> 引用它的规则列表（按 refCode 去重）。
        self.rules_using_action: dict[str, list[dict]] = {}
        # _seen_rule_actions：动作 refCode -> 已挂规则 refCode 集合（避免深比较）。
        seen_rule_actions: dict[str, set[str]] = {}
        for rule in self.rules:
            if not isinstance(rule, dict) or not _is_ref_code(rule.get(REF_KEY)):
                continue
            rule_ref = rule[REF_KEY]
            for binding in iter_rule_bindings(rule):
                action_ref = binding.get("actionRefCode")
                if _is_ref_code(action_ref):
                    seen = seen_rule_actions.setdefault(action_ref, set())
                    if rule_ref in seen:
                        continue
                    seen.add(rule_ref)
                    self.rules_using_action.setdefault(action_ref, []).append(rule)
        # actions_using_function / actions_using_algorithm：
        # 函数 / 算法 refCode -> 步骤中引用它的动作列表（同一动作只挂一次）。
        self.actions_using_function: dict[str, list[dict]] = {}
        self.actions_using_algorithm: dict[str, list[dict]] = {}
        # _seen_action_usage：(步骤类型, 目标 refCode) -> 已挂动作 refCode 集合。
        seen_action_usage: dict[tuple[str, str], set[str]] = {}
        for action in self.actions:
            if not isinstance(action, dict) or not _is_ref_code(action.get(REF_KEY)):
                continue
            for _, step in iter_action_steps(action):
                # step_config：与 stepType 同名的配置对象；未知类型跳过（校验报告）。
                step_type = step.get("stepType")
                step_config = step.get(step_type) if step_type in STEP_TYPES else None
                if not isinstance(step_config, dict):
                    continue
                self._attach_step_usage(
                    action, step_type, step_config, seen_action_usage
                )
        # rules_output_property：属性 refCode -> outputPropertyRefCode 指向它的规则列表。
        self.rules_output_property: dict[str, list[dict]] = {}
        seen_output_rules: dict[str, set[str]] = {}
        for rule in self.rules:
            if not isinstance(rule, dict) or not _is_ref_code(rule.get(REF_KEY)):
                continue
            prop_ref = rule.get("outputPropertyRefCode")
            if _is_ref_code(prop_ref):
                seen = seen_output_rules.setdefault(prop_ref, set())
                if rule[REF_KEY] in seen:
                    continue
                seen.add(rule[REF_KEY])
                self.rules_output_property.setdefault(prop_ref, []).append(rule)

    def _attach_step_usage(
        self,
        action: dict,
        step_type: str,
        step_config: dict,
        seen_usage: dict[tuple[str, str], set[str]],
    ) -> None:
        """把函数 / 算法步骤的引用挂到反向索引（同一动作对同一目标只挂一次）。

        Args:
            action: 当前动作 dict。
            step_type: 步骤类型（function / algorithm）。
            step_config: 步骤配置对象。
            seen_usage: 已挂载动作 refCode 集合映射（按步骤类型 + 目标 refCode 去重）。
        Returns:
            None。
        """
        # usage_map / ref_key：目标反向索引与步骤配置中的引用字段。
        if step_type == STEP_TYPE_FUNCTION:
            usage_map, ref_key = self.actions_using_function, "functionRefCode"
        elif step_type == STEP_TYPE_ALGORITHM:
            usage_map, ref_key = self.actions_using_algorithm, "algorithmRefCode"
        else:
            return
        ref = step_config.get(ref_key)
        if not _is_ref_code(ref):
            return
        seen = seen_usage.setdefault((step_type, ref), set())
        action_ref = action[REF_KEY]
        if action_ref in seen:
            return
        seen.add(action_ref)
        usage_map.setdefault(ref, []).append(action)

    def display(self, ref_code: str) -> str:
        """把六类元素引用展示为「名称（refCode）」；索引中找不到时原样返回。

        展示兜底不等于吞错：引用是否存在由校验模块判定。

        Args:
            ref_code: 元素稳定引用标识。
        Returns:
            展示文本。
        """
        for by_ref in (
            self.entity_by_ref,
            self.relation_by_ref,
            self.rule_by_ref,
            self.action_by_ref,
            self.algorithm_by_ref,
            self.function_by_ref,
        ):
            item = by_ref.get(ref_code)
            if item is not None:
                return f"{_display_name(item)}（{ref_code}）"
        return ref_code

    def property_display(self, ref_code: str) -> str:
        """把属性引用展示为「实体名.属性名」；找不到时原样返回。

        Args:
            ref_code: 属性稳定引用标识。
        Returns:
            展示文本。
        """
        entry = self.property_by_ref.get(ref_code)
        if entry is None:
            return ref_code
        entity, prop = entry  # entity：属性所属实体 dict；prop：属性 dict
        return f"{_display_name(entity)}.{_display_name(prop)}"

    def counts(self) -> dict[str, int]:
        """统计各段元素数量与修订号。

        Returns:
            六段元素数量与属性总数（均按模型内出现次数统计，不去重）、修订号。
        """
        property_total = 0
        for entity in self.entities:
            attrs = entity.get("attrs") if isinstance(entity, dict) else None
            property_total += len(attrs) if isinstance(attrs, list) else 0
        return {
            "entities": len(self.entities),
            "relations": len(self.relations),
            "rules": len(self.rules),
            "actions": len(self.actions),
            "algorithms": len(self.algorithms),
            "functions": len(self.functions),
            "properties": property_total,
            "revision": self.revision,
        }


# ===========四、模块调试入口==========
if __name__ == "__main__":
    # demo_entities：示例实体（商品带 2 个属性、门店带 1 个属性）。
    demo_entities = [
        {
            "refCode": "OBJ_PRODUCT",  # 商品实体引用标识
            "name": "商品",
            "attrs": [
                {"refCode": "PROP_SKU", "name": "skuId"},  # 商品 SKU 属性
                {"refCode": "PROP_NAME", "name": "商品名称"},
            ],
        },
        {
            "refCode": "OBJ_STORE",  # 门店实体引用标识
            "name": "门店",
            "attrs": [{"refCode": "PROP_STORE_CODE", "name": "门店编码"}],
        },
    ]
    # demo_relations：示例关系（商品存于门店）。
    demo_relations = [
        {"refCode": "REL_STOCK", "name": "存于", "source": "OBJ_PRODUCT", "target": "OBJ_STORE"}
    ]
    # demo_rules：示例规则（一条输出属性 + 单场景绑定动作，一条仅分支绑定动作）。
    demo_rules = [
        {
            "refCode": "RULE_A",  # 示例计算规则
            "name": "示例计算规则",
            "outputPropertyRefCode": "PROP_NAME",
            "ruleConfig": {"then": {"actions": [{"actionRefCode": "ACT_A"}]}},
        },
        {
            "refCode": "RULE_B",  # 示例多场景规则（走 branches 路径）
            "name": "示例分支规则",
            "ruleConfig": {"branches": [{"type": "if", "then": {"actions": [{"actionRefCode": "ACT_A"}]}}]},
        },
    ]
    # demo_actions：示例动作（一个函数步骤）。
    demo_actions = [
        {
            "refCode": "ACT_A",  # 示例动作
            "name": "示例动作",
            "steps": [
                {"stepType": "function", "name": "调用函数", "function": {"functionRefCode": "FUNC_A"}}
            ],
        }
    ]
    # demo_functions：示例函数。
    demo_functions = [{"refCode": "FUNC_A", "name": "示例函数"}]
    # demo_model：组装示例工作区模型（修订号 3）。
    demo_model = {
        "entities": demo_entities,
        "relations": demo_relations,
        "rules": demo_rules,
        "actions": demo_actions,
        "functions": demo_functions,
        "workspaceRevision": 3,
    }
    # index：示例模型索引。
    index = ModelIndex(demo_model, "demo-model")
    print("counts:", index.counts())
    print("display(OBJ_PRODUCT):", index.display("OBJ_PRODUCT"))
    print("display(未知引用):", index.display("OBJ_NOPE"))
    print("property_display(PROP_SKU):", index.property_display("PROP_SKU"))
    print("relations_from:", {ref: [rel["name"] for rel in rels] for ref, rels in index.relations_from.items()})
    print(
        "rules_using_action:",
        {ref: [rule["name"] for rule in rules] for ref, rules in index.rules_using_action.items()},
    )
    print(
        "actions_using_function:",
        {ref: [act["name"] for act in acts] for ref, acts in index.actions_using_function.items()},
    )
    print(
        "rules_output_property:",
        {ref: [rule["name"] for rule in rules] for ref, rules in index.rules_output_property.items()},
    )
