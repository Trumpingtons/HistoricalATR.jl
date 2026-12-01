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

"""
	count_characters(text, form = :NFD) -> Vector{Pair{Char, Int}}

The characters of `text` with how often each occurs, spaces left out, the most frequent first: the text put first in
Unicode's normalization form `form` (`:NFD`, a letter and its marks apart, so that é is e and the combining acute
accent; `:NFC`, as written together, é one character where Unicode has one; `:NFKD` or `:NFKC`, which also fold
look-alike variants, such as ſ into s; or `nothing`, the text as it is).
"""
function count_characters(text::AbstractString, form::Union{Symbol, Nothing} = :NFD)
	counts = Dict{Char, Int}()
	for character in (form === nothing ? text : Base.Unicode.normalize(text, form))
		isspace(character) || (counts[character] = get(counts, character, 0) + 1)
	end
	sort!(collect(counts); by = pair -> (-last(pair), first(pair)))
end

# What each kind of character is, from the first letter of its Unicode category
const CHARACTER_KINDS = Dict('L' => "letter", 'M' => "mark", 'N' => "digit", 'P' => "punctuation", 'S' => "sign")
# The characters of the Private Use Area, as those of the Medieval Unicode Font Initiative (MUFI) are, known by their
# kind and said in words in a note
const PRIVATE_USE_CHARACTERS = Dict('\uf1ac' => ("abbreviation", "Abbreviation sign, written like “;” or “3”: b3 for -bus, q3 for -que, s3 for sed (Medieval Unicode Font Initiative, MUFI)."))
const PRIVATE_USE_NOTE = "A character of private use, as those of the Medieval Unicode Font Initiative (MUFI) are: its meaning is given by the font, not by Unicode."

"""
	character_kind(character) -> String

What `character` is, in a word or two, from its Unicode category: a letter, a mark (combining, over or under a
letter), a digit, punctuation, a sign or other; a character of the Private Use Area, as those of the Medieval Unicode
Font Initiative (MUFI) are, by its kind where known (an abbreviation), otherwise private use. [`character_note`](@ref)
says more of the characters that need it.
"""
function character_kind(character::Char)
	category = Base.Unicode.category_abbrev(character)
	category == "Co" && return haskey(PRIVATE_USE_CHARACTERS, character) ? first(PRIVATE_USE_CHARACTERS[character]) : "private use"
	get(CHARACTER_KINDS, category[1], "other")
end

"""
	character_note(character) -> Union{String, Nothing}

What more there is to say of `character` than its kind ([`character_kind`](@ref)), in a sentence, or `nothing`: for a
character of the Private Use Area, what it stands for, where known, as the abbreviation sign U+F1AC of the Medieval
Unicode Font Initiative (MUFI) is.
"""
function character_note(character::Char)
	Base.Unicode.category_abbrev(character) == "Co" || return nothing
	haskey(PRIVATE_USE_CHARACTERS, character) ? last(PRIVATE_USE_CHARACTERS[character]) : PRIVATE_USE_NOTE
end

code_point(character::Char) = "U+" * uppercase(string(UInt32(character); base = 16, pad = 4))

# The characters of `wanted` that have a note, numbered N1, N2... in the order of their code points
note_numbers(wanted) = Dict(character => "N$(index)" for (index, character) in
	enumerate(sort!([character for (character, _) in wanted if character_note(character) !== nothing])))

"""
	show_alphabet([io,] wanted; form = :NFD)

List the characters `wanted`, pairs of a character and its count as [`count_characters`](@ref) gives them, counted in
the normalization form `form`, one to a line: the character, its code point, its count, its kind
([`character_kind`](@ref)) and, for a character with a note ([`character_note`](@ref)), the note's number, N1, N2...
in the order of the code points, the notes listed after the characters. A combining mark is shown on a dotted circle,
and a character of private use, which a terminal's font cannot show, as a box.
"""
function show_alphabet(io::IO, wanted; form::Union{Symbol, Nothing} = :NFD)
	println(io, length(wanted), " characters", form === nothing ? "" : ", in $(form)", ":")
	numbers = note_numbers(wanted)
	for (character, count) in wanted
		category = Base.Unicode.category_abbrev(character)
		shown = category in ("Mn", "Mc", "Me") ? "◌" * character : category == "Co" ? "▯" : string(character)
		println(io, rpad(shown, 4), rpad(code_point(character), 10), rpad(count, 7), rpad(character_kind(character), 14), get(numbers, character, ""))
	end
	for (character, number) in sort!(collect(numbers); by = pair -> parse(Int, last(pair)[2:end]))
		println(io, number, ": ", code_point(character), ", ", character_note(character))
	end
	any(((character, _),) -> Base.Unicode.category_abbrev(character) == "Co", wanted) &&
		println(io, "▯ A character of private use has no shape in the terminal's font; Pollis's windows show it in Junicode.")
	nothing
end
show_alphabet(wanted; form::Union{Symbol, Nothing} = :NFD) = show_alphabet(stdout, wanted; form)

"""
	write_alphabet(path, form => wanted, ...)
	write_alphabet(path, wanted; form = :NFD)

Write the characters `wanted` of one or more normalization forms, each pairs of a character and its count as
[`count_characters`](@ref) gives them, to the JSON file `path`: `forms`, each with its `form` (`"NFD"`, `"NFC"`...),
its `characters`, each with its `text`, `codepoints`, Unicode `category`, `kind` ([`character_kind`](@ref), its first
letter a capital), `note` ([`character_note`](@ref), or null) and `count`, in the order given, and `total`, the sum of
the counts. Pollis shows the file as a table to each form, side by side.
"""
function write_alphabet(path::AbstractString, forms::Pair...)
	isempty(forms) && throw(ArgumentError("write_alphabet: give at least one form => characters"))
	form_record((form, wanted)) = Dict{String, Any}("form" => form === nothing ? "" : string(form),
		"characters" => [Dict{String, Any}("text" => string(character), "codepoints" => [code_point(character)],
			"category" => Base.Unicode.category_abbrev(character), "kind" => uppercasefirst(character_kind(character)),
			"note" => character_note(character), "count" => count) for (character, count) in wanted],
		"total" => sum(last, wanted; init = 0))
	write(path, JSON.json(Dict("forms" => [form_record(pair) for pair in forms])))
	nothing
end
write_alphabet(path::AbstractString, wanted::AbstractVector; form::Union{Symbol, Nothing} = :NFD) = write_alphabet(path, form => wanted)
