# Navigation prompt styles

The default tuple and relation-stage templates are loaded from this directory.
To experiment with another style, copy both templates into a new directory and
pass --prompt-dir PATH. Each template uses Python string.Template placeholders
($name or ${name}); JSON braces are literal. Use $$ for a literal dollar sign.
Keep all existing placeholders, although their order and surrounding prose can
change. Missing/unknown placeholders fail at startup. Keep the JSON action/stop
and relation/stop contracts consistent with the controller. Demonstration hop
formatting, parse-correction prompts, and other workflows are not templated.
Template hashes are stored in result metadata and the combined fingerprint is
part of the result filename.
