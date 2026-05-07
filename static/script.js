window.onload = function() {

    const book = document.getElementById('book');

    const overlay = document.getElementById('overlay');

    setTimeout(() => {

        book.classList.add('open');

        let msg = new SpeechSynthesisUtterance(
            "Welcome to Automatic Music Classification"
        );

        msg.rate = 1;

        msg.pitch = 1;

        window.speechSynthesis.speak(msg);

    }, 500);

    setTimeout(() => {

        overlay.classList.add('visible');

    }, 10000);
};


/* MOVE TO UPLOAD PAGE */

document.addEventListener('keydown', function() {

    const homePage = document.getElementById('homePage');

    const uploadPage = document.getElementById('uploadPage');

    homePage.classList.remove('active');

    uploadPage.classList.add('active');

});