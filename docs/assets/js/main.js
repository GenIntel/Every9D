// Copy buttons for code blocks. The page works without this script.
document.querySelectorAll("button.copy").forEach(function (btn) {
  btn.addEventListener("click", function () {
    var code = document.getElementById(btn.dataset.target);
    if (!code) return;
    var text = code.textContent;
    var done = function () {
      var old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(function () { btn.textContent = old; }, 1500);
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(done);
    } else {
      var range = document.createRange();
      range.selectNodeContents(code);
      var sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      try { document.execCommand("copy"); done(); } catch (e) { /* selection stays for manual copy */ }
    }
  });
});

// Hairline under the navigation bar once the page has scrolled.
(function () {
  var nav = document.querySelector(".top");
  if (!nav) return;
  var set = function () { nav.classList.toggle("is-stuck", window.scrollY > 8); };
  set();
  window.addEventListener("scroll", set, { passive: true });
})();
