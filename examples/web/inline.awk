# A page as `pinfer serve` gives it: the line that links common.css and the
# one that loads common.js each replaced by the file itself, so the page is
# one file that needs nothing else. The Makefile runs it on each page:
#   awk -v dir=examples/web -f examples/web/inline.awk examples/web/chat.html
$0 == "<link rel=\"stylesheet\" href=\"common.css\">" { put("style", dir "/common.css"); next }
$0 == "<script src=\"common.js\"></script>"           { put("script", dir "/common.js"); next }
{ print }
function put(tag, file,    l) {
  print "<" tag ">"
  while ((getline l < file) > 0) print l
  close(file)
  print "</" tag ">"
}
