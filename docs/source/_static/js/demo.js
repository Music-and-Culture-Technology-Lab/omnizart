/*
 * Load a demo player once it is opened, since each one downloads and decodes all of its tracks.
 * The toggle event doesn't bubble, so it is captured at the document. This also keeps it working
 * after the theme re-creates the page content.
 */
document.addEventListener("toggle", function(event) {
    var demo = event.target;

    if (!demo.matches("details.demo")) {
        return;
    }

    var frame = demo.querySelector("iframe");

    if (demo.open && !frame.hasAttribute("src")) {
        frame.src = frame.dataset.src;
    } else if (!demo.open && frame.contentWindow.playlist) {
        frame.contentWindow.playlist.getEventEmitter().emit("pause");
    }
}, true);
