# The characters of a transcription: its text read from ALTO, PAGE or text files, and the characters counted in it
# listed with their code points, Unicode categories and kinds, in the REPL and as a JSON file Pollis shows.

"""
	transcription_text(path) -> String

The text of a transcription: the text of the lines of an ALTO or PAGE file, read with [`read_page`](@ref), or of a
`.txt` file as it is, or of every such file of the folder `path`, in the order of their names ([`page_files`](@ref)),
one line of the page to a line.
"""
function transcription_text(path::AbstractString)
	text(file) = endswith(lowercase(file), ".xml") ? join((line.text for line in read_page(file).lines), "\n") : read(file, String)
	join((text(file) for file in page_files(path; extensions = (".xml", ".txt"))), "\n")
end

# What each kind of character is, from the first letter of its Unicode category
const CHARACTER_KINDS = Dict('L' => "letter", 'M' => "mark over a letter", 'N' => "digit", 'P' => "punctuation", 'S' => "sign")
# The characters of the Private Use Area, as those of the Medieval Unicode Font Initiative (MUFI) are, said in words
const PRIVATE_USE_CHARACTERS = Dict('' => "abbreviation sign, written like “;” or “3”: b3 for -bus, q3 for -que, s3 for sed (Medieval Unicode Font Initiative, MUFI)")

"""
	character_kind(character) -> String

What `character` is, in words, from its Unicode category: a letter, a mark over a letter, a digit, punctuation, a sign
or other; a character of the Private Use Area, as those of the Medieval Unicode Font Initiative (MUFI) are, said in
words where known.
"""
function character_kind(character::Char)
	category = Base.Unicode.category_abbrev(character)
	category == "Co" ? get(PRIVATE_USE_CHARACTERS, character, "a character of private use (Medieval Unicode Font Initiative, MUFI)") : get(CHARACTER_KINDS, category[1], "other")
end

code_point(character::Char) = "U+" * uppercase(string(UInt32(character); base = 16, pad = 4))

"""
	show_alphabet([io,] wanted)

List the characters `wanted`, pairs of a character and its count such as `sort!(collect(counts); by = last, rev =
true)` gives, one to a line: the character, its code point, its count and its kind ([`character_kind`](@ref)). A
combining mark is shown on a dotted circle, and a character of private use, which a terminal's font cannot show, as a
box.
"""
function show_alphabet(io::IO, wanted)
	println(io, length(wanted), " characters, in NFD:")
	for (character, count) in wanted
		category = Base.Unicode.category_abbrev(character)
		shown = category in ("Mn", "Mc", "Me") ? "◌" * character : category == "Co" ? "▯" : string(character)
		println(io, rpad(shown, 4), rpad(code_point(character), 10), rpad(count, 7), character_kind(character))
	end
	any(((character, _),) -> Base.Unicode.category_abbrev(character) == "Co", wanted) &&
		println(io, "▯ A character of private use has no shape in the terminal's font; Pollis's windows show it in Junicode.")
	nothing
end
show_alphabet(wanted) = show_alphabet(stdout, wanted)

"""
	write_alphabet(path, wanted)

Write the characters `wanted`, pairs of a character and its count, to the JSON file `path`: `characters`, each with
its `text`, `codepoints`, Unicode `category`, `kind` ([`character_kind`](@ref), its first letter a capital) and
`count`, in the order given, and `total`, the sum of the counts. Pollis shows the file as a table.
"""
function write_alphabet(path::AbstractString, wanted)
	characters = [Dict{String, Any}("text" => string(character), "codepoints" => [code_point(character)],
		"category" => Base.Unicode.category_abbrev(character), "kind" => uppercasefirst(character_kind(character)), "count" => count)
		for (character, count) in wanted]
	write(path, JSON.json(Dict("characters" => characters, "total" => sum(last, wanted; init = 0))))
	nothing
end
