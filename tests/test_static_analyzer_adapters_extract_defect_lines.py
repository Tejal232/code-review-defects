from crdefects.baselines import (
    build_pylint_command,
    build_spotbugs_command,
    parse_pylint_json,
    parse_spotbugs_xml,
)

PYLINT_JSON = """[
  {"path": "pkg/service.py", "line": 42, "message-id": "W0612",
   "symbol": "unused-variable", "message": "Unused variable 'tmp'"},
  {"path": "pkg/service.py", "line": 7, "message-id": "E1101",
   "symbol": "no-member", "message": "Instance has no 'debit' member"}
]"""

SPOTBUGS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<BugCollection version="4.8.6">
  <BugInstance type="NP_NULL_ON_SOME_PATH" priority="2" abbrev="NP" category="CORRECTNESS">
    <LongMessage>Possible null pointer dereference of order</LongMessage>
    <Class classname="com.acme.Order">
      <SourceLine classname="com.acme.Order" start="1" end="90"
                  sourcepath="com/acme/Order.java" sourcefile="Order.java"/>
    </Class>
    <SourceLine classname="com.acme.Order" start="42" end="42"
                sourcepath="com/acme/Order.java" sourcefile="Order.java" primary="true"/>
  </BugInstance>
</BugCollection>"""


def test_pylint_adapter_extracts_file_line_and_rule():
    locations = parse_pylint_json(PYLINT_JSON)
    assert [(loc.path, loc.line, loc.rule, loc.tool) for loc in locations] == [
        ("pkg/service.py", 42, "W0612", "pylint"),
        ("pkg/service.py", 7, "E1101", "pylint"),
    ]


def test_spotbugs_adapter_prefers_primary_source_line_over_class_range():
    (location,) = parse_spotbugs_xml(SPOTBUGS_XML)
    assert location.path == "com/acme/Order.java"
    assert location.line == 42
    assert location.rule == "NP_NULL_ON_SOME_PATH"


def test_command_builders_are_plain_arg_lists():
    assert build_pylint_command(["a.py"])[:2] == ["pylint", "--output-format=json2"]
    spotbugs = build_spotbugs_command(["lib.jar"], "target/classes")
    assert "spotbugs" in spotbugs[0] and spotbugs[-1] == "target/classes"
