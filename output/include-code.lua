-- Pulls code from the project's scripts into the report when it renders, so the report always shows the
-- current code, and folds each piece into a collapsed "Show code" block.
--
-- In finalreport.qmd:
--   ```{.python include="../code/schedule_status.py" start="EARLY_S = 60" end="dtype=\"string\")" summary="..."}
--   ```
-- include: the script, relative to finalreport.qmd
-- start / end: text found on the first and last line to show (both lines are included). The end is the first
--              line after the start that has that text. Leave both out to show the whole file.
-- summary: the label on the collapsed block

local function read_lines(path)
  local f = io.open(path, "r")
  if not f then
    error("include-code.lua: can't open " .. path)
  end
  local lines = {}
  for line in f:lines() do
    lines[#lines + 1] = (line:gsub("\r$", ""))
  end
  f:close()
  return lines
end

local function find_line(lines, text, from, file)
  for i = from, #lines do
    if lines[i]:find(text, 1, true) then
      return i
    end
  end
  error("include-code.lua: no line with '" .. text .. "' in " .. file .. " (after line " .. from .. ")")
end

function CodeBlock(el)
  local file = el.attributes["include"]
  if not file then
    return nil
  end
  local base = pandoc.path.directory(quarto.doc.input_file)
  local lines = read_lines(pandoc.path.join({ base, file }))

  local start_text, end_text = el.attributes["start"], el.attributes["end"]
  local first = start_text and find_line(lines, start_text, 1, file) or 1
  local last = end_text and find_line(lines, end_text, first, file) or #lines

  local summary = el.attributes["summary"] or "Show code"
  local where = file:gsub("^%.%./", "")
  if start_text or end_text then
    where = where .. ", lines " .. first .. "-" .. last
  end

  el.text = table.concat(lines, "\n", first, last)
  el.attributes["include"], el.attributes["start"], el.attributes["end"], el.attributes["summary"] = nil, nil, nil, nil
  el.classes:insert("number-lines")
  el.attributes["startFrom"] = tostring(first)   -- line numbers match the script

  return {
    pandoc.RawBlock("html", '<details class="code-fold report-code"><summary>' .. summary
      .. ' <span class="code-src">' .. where .. "</span></summary>"),
    el,
    pandoc.RawBlock("html", "</details>"),
  }
end
