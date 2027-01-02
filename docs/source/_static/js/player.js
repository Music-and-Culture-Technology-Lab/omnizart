/*
 * The player of the demo page, built on top of waveform-playlist.
 * Options: https://github.com/naomiaro/waveform-playlist/#playlist-options
 */
var playlist;

function icon(path) {
    return '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + path + '"/></svg>';
}

function formatTime(seconds) {
    var rest = Math.floor(seconds % 60);

    return Math.floor(seconds / 60) + ":" + (rest < 10 ? "0" : "") + rest;
}

function loadPlayer(tracks) {
    document.body.innerHTML =
        '<div class="player loading">' +
        '  <div class="status" role="status"><span>Loading the tracks...</span><progress max="100" value="0"></progress></div>' +
        '  <div class="toolbar">' +
        '    <button class="rewind" title="Back to the start" aria-label="Back to the start">' + icon("M6 5h2v14H6zM20 5v14L9 12z") + '</button>' +
        '    <button class="toggle" title="Play" aria-label="Play">' + icon("M8 5v14l11-7z") + icon("M6 5h4v14H6zM14 5h4v14h-4z") + '</button>' +
        '    <span class="time"><b>0:00</b> / <span class="duration">0:00</span></span>' +
        '    <label class="volume" title="Master volume">' + icon("M3 9v6h4l5 5V4L7 9zM16.5 12A4.5 4.5 0 0 0 14 8v8a4.5 4.5 0 0 0 2.5-4zM14 3.2v2.1a7 7 0 0 1 0 13.4v2.1a9 9 0 0 0 0-17.6z") +
        '      <input type="range" min="0" max="100" value="100" aria-label="Master volume"></label>' +
        '    <button class="zoom-out" title="Zoom out" aria-label="Zoom out">' + icon("M5 11h14v2H5z") + '</button>' +
        '    <button class="zoom-in" title="Zoom in" aria-label="Zoom in">' + icon("M5 11h6V5h2v6h6v2h-6v6h-2v-6H5z") + '</button>' +
        '  </div>' +
        '  <div class="tracks"></div>' +
        '</div>';

    var find = document.querySelector.bind(document);
    var player = find(".player");
    var toggle = find(".toggle");
    var progress = {};

    playlist = WaveformPlaylist.init({
        container: find(".tracks"),
        samplesPerPixel: 10000,
        zoomLevels: [1000, 3000, 5000, 10000, 20000],
        waveHeight: 76,
        isAutomaticScroll: true,
        colors: {
            // has to match the background in player.css
            waveOutlineColor: "#FFFFFF",
            timeColor: "#8A91B4"
        },
        controls: {
            show: true,
            width: window.innerWidth < 600 ? 132 : 180
        }
    });

    var ee = playlist.getEventEmitter();

    // Fit the frame to the player, since the height depends on the number of tracks.
    function fitFrame() {
        if (window.frameElement) {
            window.frameElement.style.height = player.offsetHeight + "px";
        }
    }

    // The canvases cover the wave with the background color, so they have to change along with it.
    function setDark(dark) {
        var color = dark ? "#0F1224" : "#FFFFFF";

        document.documentElement.classList.toggle("dark", dark);
        playlist.colors.waveOutlineColor = color;
        document.querySelectorAll(".channel canvas").forEach(function(canvas) {
            var context = canvas.getContext("2d");

            context.save();
            context.globalCompositeOperation = "source-in";
            context.fillStyle = color;
            context.fillRect(0, 0, canvas.width, canvas.height);
            context.restore();
        });
    }

    // Follow the dark mode of the page around the player.
    function followPage() {
        var page = window.parent.document.body;
        var update = function() {
            setDark(page.classList.contains("theme-dark"));
        };

        new MutationObserver(update).observe(page, { attributes: true, attributeFilter: ["class"] });
        update();
    }

    function setPlaying(playing) {
        player.classList.toggle("playing", playing);
        toggle.title = playing ? "Pause" : "Play";
        toggle.setAttribute("aria-label", toggle.title);
    }

    function setStatus(text, percent) {
        find(".status span").textContent = text;
        find(".status progress").value = percent;
    }

    toggle.addEventListener("click", function() {
        ee.emit(player.classList.contains("playing") ? "pause" : "play");
    });
    find(".rewind").addEventListener("click", function() {
        ee.emit("rewind");
    });
    find(".zoom-in").addEventListener("click", function() {
        ee.emit("zoomin");
    });
    find(".zoom-out").addEventListener("click", function() {
        ee.emit("zoomout");
    });
    find(".volume input").addEventListener("input", function(event) {
        ee.emit("mastervolumechange", event.target.value);
    });

    ee.on("play", setPlaying.bind(null, true));
    ["pause", "stop", "rewind", "finished"].forEach(function(name) {
        ee.on(name, setPlaying.bind(null, false));
    });
    ee.on("timeupdate", function(seconds) {
        find(".time b").textContent = formatTime(seconds);
    });
    ee.on("select", function(start) {
        find(".time b").textContent = formatTime(start);
    });

    // The waveforms only show up once every track is loaded, so show the progress until then.
    ee.on("loadprogress", function(percent, src) {
        if (player.classList.contains("failed")) {
            return;
        }

        progress[src] = percent;

        var total = Object.keys(progress).reduce(function(sum, name) {
            return sum + progress[name];
        }, 0);
        var average = Math.floor(total / tracks.length);

        setStatus(average < 100 ? "Loading the tracks... " + average + "%" : "Preparing the player...", average);
    });
    ee.on("audiosourceserror", function() {
        player.classList.add("failed");
        setStatus("The tracks could not be loaded.", 0);
    });
    ee.on("audiosourcesrendered", function() {
        player.classList.remove("loading");
        find(".duration").textContent = formatTime(playlist.duration);
        fitFrame();
    });

    followPage();
    fitFrame();
    playlist.load(tracks.map(function(track) {
        // the name without extras like "(?)" picks the color in player.css
        track.customClass = track.name.toLowerCase().replace(/[^a-z ]/g, "").trim().replace(/ /g, "-");
        return track;
    }));
}
