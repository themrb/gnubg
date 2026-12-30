/*
 * Copyright (C) 2003 Joern Thyssen <jth@gnubg.org>
 * Copyright (C) 2007-2024 the AUTHORS
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "config.h"

#include <glib.h>
#include <glib/gstdio.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <locale.h>

#include "backgammon.h"
#include "eval.h"
#include "positionid.h"
#include "bearoff.h"
#include "lib/simd.h"
#include "multithread.h"

static cubeinfo ci;
static cubeinfo ciJacoby;

typedef enum {
    HYPER_OVER,
    HYPER_BEAROFF,
    HYPER_CONTACT,
    HYPER_ILLEGAL
} hyperclass;

enum {
    EQUITY_CUBELESS = 0,
    EQUITY_OWNED = 1,
    EQUITY_CENTER = 2,
    EQUITY_CENTER_JACOBY = 3,
    EQUITY_OPPONENT = 4
};

typedef struct {

    double arOutput[NUM_OUTPUTS];
    double arEquity[5];

} hyperequity;

extern void
MT_CloseThreads(void)
{
    return;
}

/* One move's evaluation stays on one thread here: multithread.c is not linked in. */
unsigned int cMoveThreads = 1;
unsigned int nMoveThreadsPlies = 3;

extern void
MT_RunMoveTasks(unsigned int n, MoveTaskFun fun, void *data)
{
    unsigned int i;

    for (i = 0; i < n; i++)
        fun(data, i);
}

static hyperclass
ClassifyHyper(TanBoard anBoard)
{

    int i;
    int nOppBack, nBack;

    /* check if both players has chequers on the same point
     * (exclusive the bar) */

    for (i = 0; i < 24; ++i)
        if (anBoard[0][i] && anBoard[1][23 - i])
            return HYPER_ILLEGAL;

    /* which chequer is furthest back */

    for (nOppBack = 24; nOppBack >= 0; --nOppBack) {
        if (anBoard[0][nOppBack]) {
            break;
        }
    }

    for (nBack = 24; nBack >= 0; --nBack) {
        if (anBoard[1][nBack]) {
            break;
        }
    }

    if (nBack < 0 || nOppBack < 0)
        return HYPER_OVER;

    if (nBack + nOppBack > 22)
        return HYPER_CONTACT;

    return HYPER_BEAROFF;

}

static bgvariation
HyperVariation(const int nC)
{

    switch (nC) {
    case 1:
        return VARIATION_HYPERGAMMON_1;
    case 2:
        return VARIATION_HYPERGAMMON_2;
    case 3:
        return VARIATION_HYPERGAMMON_3;
    }

    g_assert_not_reached();
    return VARIATION_HYPERGAMMON_1; /* for fussy compilers */

}

static void
HyperOver(const TanBoard anBoard, double ar[NUM_OUTPUTS], const int nC)
{

    float arTemp[NUM_OUTPUTS];
    unsigned int i;

    EvalOver(anBoard, arTemp, HyperVariation(nC), NULL);

    for (i = 0; i < NUM_OUTPUTS; ++i)
        ar[i] = arTemp[i];

}


static double
HyperUtility(const double ar[NUM_OUTPUTS], const cubeinfo * pci)
{

    g_assert(!pci->nMatchTo);

    return ar[OUTPUT_WIN] * 2.0 - 1.0 +
        (ar[OUTPUT_WINGAMMON] - ar[OUTPUT_LOSEGAMMON]) * pci->arGammonPrice[0] +
        (ar[OUTPUT_WINBACKGAMMON] - ar[OUTPUT_LOSEBACKGAMMON]) * pci->arGammonPrice[1];

}


static void
InvertHyperEvaluation(double ar[NUM_OUTPUTS])
{

    double r;

    ar[OUTPUT_WIN] = 1.0 - ar[OUTPUT_WIN];
    r = ar[OUTPUT_WINGAMMON];
    ar[OUTPUT_WINGAMMON] = ar[OUTPUT_LOSEGAMMON];
    ar[OUTPUT_LOSEGAMMON] = r;
    r = ar[OUTPUT_WINBACKGAMMON];
    ar[OUTPUT_WINBACKGAMMON] = ar[OUTPUT_LOSEBACKGAMMON];
    ar[OUTPUT_LOSEBACKGAMMON] = r;

}


static void
StartGuessHyper(hyperequity ahe[], const int nC, bearoffcontext * UNUSED(pbc))
{

    int i, j;
    unsigned int k;
    int nPos = Combination(25 + nC, nC);
    TanBoard anBoard;

    int ai[4] = { 0, 0, 0, 0 };

    for (i = 0; i < nPos; ++i) {
        for (j = 0; j < nPos; ++j) {

            PositionFromBearoff(anBoard[0], j, 25, nC);
            PositionFromBearoff(anBoard[1], i, 25, nC);

            switch (ClassifyHyper(anBoard)) {
            case HYPER_OVER:
                HyperOver((ConstTanBoard) anBoard, ahe[i * nPos + j].arOutput, nC);

                for (k = 0; k < 5; ++k)
                    ahe[i * nPos + j].arEquity[k] = HyperUtility(ahe[i * nPos + j].arOutput, &ci);

                /* special calc for Jacoby rule */

                ahe[i * nPos + j].arEquity[EQUITY_CENTER_JACOBY] = HyperUtility(ahe[i * nPos + j].arOutput, &ciJacoby);

                ++ai[0];

                break;

            case HYPER_CONTACT:
                ++ai[1];
                --ai[2];
#if defined(HAVE_FUNC_ATTRIBUTE_FALLTHROUGH)
                __attribute__ ((fallthrough));
#endif
            case HYPER_BEAROFF:

                for (k = 1; k < 5; ++k)
                    ahe[i * nPos + j].arEquity[k] = 0.0;

                ahe[i * nPos + j].arOutput[0] = 1.0;
                ahe[i * nPos + j].arOutput[1] = 1.0;
                ahe[i * nPos + j].arOutput[2] = 0.0;
                ahe[i * nPos + j].arOutput[3] = 0.0;
                ahe[i * nPos + j].arOutput[4] = 0.0;
                ahe[i * nPos + j].arEquity[0] = HyperUtility(ahe[i * nPos + j].arOutput, &ci);

                ++ai[2];

                break;

            case HYPER_ILLEGAL:

                /* Illegal-position hyperequity entries must be byte-zeroed. */

                memset(&ahe[i * nPos + j], 0, sizeof(ahe[i * nPos + j]));
                ++ai[3];

                break;

            default:

                g_assert_not_reached();

            }

        }
    }

    g_print("%-25s: %10d\n", _("Number of game-over positions"), ai[0]);
    g_print("%-25s: %10d\n", _("Number of non-contact positions"), ai[2]);
    g_print("%-25s: %10d\n", _("Number of contact positions"), ai[1]);
    g_print("%-25s: %10d\n", _("Total number of legal positions"), ai[0] + ai[2] + ai[1]);
    g_print("%-25s: %10d\n", _("Number of illegal positions"), ai[3]);
    g_print("%-25s: %10d\n", _("Total number of positions in file"), nPos * nPos);

}


static void
StartFromDatabase(hyperequity ahe[], const int nC, const char *szFilename)
{

    FILE *pf;
    int nPos = Combination(25 + nC, nC);
    unsigned char ac[28];
    char szHeader[40];
    unsigned int us;
    int i, j, k;
    long lSize;
    const long lExpectedSize = (long) sizeof(szHeader) + (long) nPos * nPos * (long) sizeof(ac);
    double r;

    if (!(pf = g_fopen(szFilename, "rb"))) {
        perror(szFilename);
        exit(2);
    }

    if (fread(szHeader, 1, sizeof(szHeader), pf) != sizeof(szHeader)) {
        g_printerr(_("Invalid restart database header: %s\n"), szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    if (memcmp(szHeader, "gnubg-H", 7) != 0 || szHeader[39] != '\n') {
        g_printerr(_("Invalid restart database header: %s\n"), szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    if (szHeader[7] != '0' + nC) {
        g_printerr(_("Restart database has a different number of chequers: %s\n"), szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    if (fseek(pf, 0L, SEEK_END) != 0) {
        perror(szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    lSize = ftell(pf);
    if (lSize < 0) {
        perror(szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    if (lSize != lExpectedSize) {
        g_printerr(_("Restart database has wrong size: %s\n"), szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    if (fseek(pf, (long) sizeof(szHeader), SEEK_SET) != 0) {
        perror(szFilename);
        fclose(pf);
        exit(EXIT_FAILURE);
    }

    for (i = 0; i < nPos; ++i)
        for (j = 0; j < nPos; ++j) {

            if (fread(ac, 1, 28, pf) != 28) {
                perror(szFilename);
                exit(EXIT_FAILURE);
            }

            for (k = 0; k < NUM_OUTPUTS; ++k) {
                us = ac[3 * k] | (ac[3 * k + 1]) << 8 | (ac[3 * k + 2]) << 16;
                r = (double) us / 16777215.0;
                g_assert(r >= 0 && r <= 1);
                ahe[i * nPos + j].arOutput[k] = r;
            }

            for (k = 0; k < 4; ++k) {
                us = ac[15 + 3 * k] | (ac[15 + 3 * k + 1]) << 8 | (ac[15 + 3 * k + 2]) << 16;
                r = ((double) us / 16777215.0 - 0.5) * 6.0;
                g_assert(r >= -3 && r <= 3);
                ahe[i * nPos + j].arEquity[k + 1] = r;
            }

            ahe[i * nPos + j].arEquity[0] = HyperUtility(ahe[i * nPos + j].arOutput, &ci);

        }



    fclose(pf);

}



/*
 * Calculate oo-norm the difference of two vectors.
 *
 */

static double
NormOO(const double ar[], const int n)
{

    int i;
    double r = 0;

    g_assert(n > 0);

    for (i = 0; i < n; ++i) {
        g_assert(ar[i] >= 0.0);
        if (r < ar[i])
            r = ar[i];
    }

    return r;

}


static double
CubeEquity(const double rND, const double rDT, const double rDP)
{

    if ((2.0 * rDT) >= rND && rDP >= rND) {
        /* it's a double */

        if ((2.0 * rDT) >= rDP)
            /* double, pass */
            return rDP;
        else
            /* double, take */
            return 2.0 * rDT;

    } else
        /* no double */

        return rND;

}


static void
HyperEquity(const int nUs, const int nThem, hyperequity * phe, const int nC, const hyperequity aheOld[], double arNorm[])
{

    TanBoard anBoard;
    TanBoard anBoardTemp;
    movelist ml;
    int i, j;
    unsigned int k;
    int nUsNew, nThemNew;
    hyperequity heBest;
    hyperequity heOld;
    hyperequity heNew;
    int nPos;
    const hyperequity *phex;
    double r;

    g_assert(nC >= 1 && nC <= 3);

    nPos = Combination(25 + nC, nC);

    g_assert(nUs >= 0 && nUs < nPos);
    g_assert(nThem >= 0 && nThem < nPos);

    /* save old hyper equity */

    memcpy(&heOld, phe, sizeof(heOld));

    /* generate board for position */

    PositionFromBearoff(anBoard[0], nThem, 25, nC);
    PositionFromBearoff(anBoard[1], nUs, 25, nC);

    switch (ClassifyHyper(anBoard)) {
    case HYPER_OVER:

        HyperOver((ConstTanBoard) anBoard, phe->arOutput, nC);

        for (k = 0; k < 5; ++k)
            phe->arEquity[k] = HyperUtility(phe->arOutput, &ci);

        /* special calc for Jacoby rule */

        phe->arEquity[EQUITY_CENTER_JACOBY] = HyperUtility(phe->arOutput, &ciJacoby);

        return;

    case HYPER_ILLEGAL:

        /* Keep illegal-position hyperequity entries byte-zeroed across restarts. */

        memset(phe, 0, sizeof(*phe));
        return;

    case HYPER_BEAROFF:
    case HYPER_CONTACT:

        for (k = 0; k < NUM_OUTPUTS; ++k)
            heNew.arOutput[k] = 0.0;
        for (k = 0; k < 5; ++k)
            heNew.arEquity[k] = 0.0;

        for (i = 1; i <= 6; ++i)
            for (j = 1; j <= i; ++j) {

                GenerateMoves(&ml, (ConstTanBoard) anBoard, i, j, FALSE);

                if (ml.cMoves) {

                    /* at least one legal move: find the equity of the best move */

                    for (k = 0; k < 5; ++k)
                        heBest.arEquity[k] = -10000.0;

                    for (k = 0; k < ml.cMoves; ++k) {

                        PositionFromKey(anBoardTemp, &ml.amMoves[k].key);

                        nUsNew = PositionBearoff(anBoardTemp[1], 25, nC);
                        nThemNew = PositionBearoff(anBoardTemp[0], 25, nC);

                        g_assert(nUsNew >= 0);
                        g_assert(nUsNew < nUs);
                        g_assert(nThemNew >= 0);
                        g_assert(nThemNew < nPos);

                        /* cubeless */

                        phex = &aheOld[nPos * nThemNew + nUsNew];

                        r = -phex->arEquity[EQUITY_CUBELESS];

                        if (r >= heBest.arEquity[EQUITY_CUBELESS]) {
                            memcpy(heBest.arOutput, phex->arOutput, sizeof(heBest.arOutput));
                            InvertHyperEvaluation(heBest.arOutput);
                            heBest.arEquity[EQUITY_CUBELESS] = r;
                        }

                        /* I own cube:
                         * from opponent's view he doesn't own cube */

                        r = -phex->arEquity[EQUITY_OPPONENT];

                        if (r >= heBest.arEquity[EQUITY_OWNED])
                            heBest.arEquity[EQUITY_OWNED] = r;

                        /* Centered cube, i.e., centered for opponent too */

                        r = -CubeEquity(phex->arEquity[EQUITY_CENTER], phex->arEquity[EQUITY_OPPONENT], +1.0);

                        if (r >= heBest.arEquity[EQUITY_CENTER])
                            heBest.arEquity[EQUITY_CENTER] = r;

                        /* centered cube with Jacoby rule */

                        r = -CubeEquity(phex->arEquity[EQUITY_CENTER_JACOBY], phex->arEquity[EQUITY_OPPONENT], +1.0);

                        if (r >= heBest.arEquity[EQUITY_CENTER_JACOBY])
                            heBest.arEquity[EQUITY_CENTER_JACOBY] = r;

                        /* Opponent owns cube: from opponent's view he owns cube */

                        r = -CubeEquity(phex->arEquity[EQUITY_OWNED], phex->arEquity[EQUITY_OPPONENT], +1.0);

                        if (r >= heBest.arEquity[EQUITY_OPPONENT])
                            heBest.arEquity[EQUITY_OPPONENT] = r;

                    }

                    /* A best move must have been found for each equity. */
                    for (k = 0; k < 5; ++k)
                        g_assert(heBest.arEquity[k] >= -3.0);

                } else {

                    /* no legal moves: equity is minus the equity of the reverse
                     * position, which has the opponent on roll */

                    memcpy(&heBest, &aheOld[nPos * nThem + nUs], sizeof(heBest));

                    InvertHyperEvaluation(heBest.arOutput);

                    for (k = 0; k < 5; ++k)
                        heBest.arEquity[k] = -heBest.arEquity[k];

                }

                /* sum up equities */

                for (k = 0; k < NUM_OUTPUTS; ++k)
                    heNew.arOutput[k] += (i == j) ? heBest.arOutput[k] : 2.0 * heBest.arOutput[k];
                for (k = 0; k < 5; ++k)
                    heNew.arEquity[k] += (i == j) ? heBest.arEquity[k] : 2.0 * heBest.arEquity[k];

            }

        /* normalise */

        for (k = 0; k < NUM_OUTPUTS; ++k)
            phe->arOutput[k] = heNew.arOutput[k] / 36.0;
        for (k = 0; k < 5; ++k)
            phe->arEquity[k] = heNew.arEquity[k] / 36.0;

        break;

    }

    /* calculate contribution to norm */

    for (k = 0; k < NUM_OUTPUTS; ++k) {
        r = fabs(phe->arOutput[k] - heOld.arOutput[k]);
        if (r > arNorm[k]) {
            arNorm[k] = r;
        }
    }
    for (k = 0; k < 5; ++k) {
        r = fabs(phe->arEquity[k] - heOld.arEquity[k]);
        if (r > arNorm[5 + k]) {
            arNorm[5 + k] = r;
        }
    }


}


static void
CalcNewEquity(hyperequity ahe[], const int nC, double arNorm[])
{

    int i, j;
    int nPos = Combination(25 + nC, nC);

    for (i = 0; i < 10; ++i)
        arNorm[i] = 0.0;

    for (i = 0; i < nPos; ++i) {

        g_print("\r%d/%d              ", i + 1, nPos);
        fflush(stdout);

        for (j = 0; j < nPos; ++j) {

            HyperEquity(i, j, &ahe[i * nPos + j], nC, ahe, arNorm);

        }

    }

    g_print("\n");

}

static void
WriteEquity(FILE * pf, const double r)
{

    unsigned int us;

    g_assert(r >= -3.0 && r <= 3.0);

    us = (unsigned int) ((r / 6.0 + 0.5) * 0xFFFFFF + 0.5);

    putc(us & 0xFF, pf);
    putc((us >> 8) & 0xFF, pf);
    putc((us >> 16) & 0xFF, pf);


}

static void
WriteProb(FILE * pf, const double r)
{

    unsigned int us;

    g_assert(r >= 0.0 && r <= 1.0);

    us = (unsigned int) (r * 0xFFFFFF + 0.5);

    putc(us & 0xFF, pf);
    putc((us >> 8) & 0xFF, pf);
    putc((us >> 16) & 0xFF, pf);

}


static int
WriteHyperFileRaw(const char *szFilename, const hyperequity ahe[], const int nC)
{

    int nPos = Combination(25 + nC, nC);
    int i, j, k;
    char sz[41];
    FILE *pf;


    if (!(pf = g_fopen(szFilename, "w+b"))) {
        perror(szFilename);
        return FALSE;
    }

    sprintf(sz, "gnubg-H%dxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n", nC);
    fputs(sz, pf);


    for (i = 0; i < nPos; ++i)
        for (j = 0; j < nPos; ++j) {
            for (k = 0; k < NUM_OUTPUTS; ++k)
                WriteProb(pf, ahe[i * nPos + j].arOutput[k]);
            for (k = 1; k < 5; ++k)
                WriteEquity(pf, ahe[i * nPos + j].arEquity[k]);
            putc(0, pf);        /* padding */

        }

    if (ferror(pf)) {
        perror(szFilename);
        fclose(pf);
        return FALSE;
    }

    if (fclose(pf) == EOF) {
        perror(szFilename);
        return FALSE;
    }

    return TRUE;

}


static int
WriteHyperFile(const char *szFilename, const hyperequity ahe[], const int nC)
{

#if defined(WIN32)
    return WriteHyperFileRaw(szFilename, ahe, nC);
#else
    char *tmpfile = g_strdup_printf("%s.new", szFilename);
    int fResult = FALSE;

    if (WriteHyperFileRaw(tmpfile, ahe, nC)) {
        if (!g_rename(tmpfile, szFilename))
            fResult = TRUE;
        else
            perror(szFilename);
    }

    if (!fResult)
        g_unlink(tmpfile);

    g_free(tmpfile);

    return fResult;
#endif

}


extern int
main(int argc, char **argv)
{

    int nC = 3;
    hyperequity *aheEquity;
    int nPos;
    double rNorm;
    double rEpsilon = 1.0e-5;
    gchar *szEpsilon = NULL;
    bearoffcontext *pbc = NULL;
    int it;
    char *szCheckpoint = NULL;
    double arNorm[10];
    time_t t0, t1, t2, t3;
    char *szOutput = NULL;
    char *szRestart = NULL;
    int fCheckPoint = TRUE;
    int fError = FALSE;
    char *pchEnd;
    const char *pch;
    double rParsedEpsilon;

    GOptionEntry ao[] = {
        {"chequers", 'c', 0, G_OPTION_ARG_INT, &nC,
         N_("The number of chequers (0<C<4). Default is 3"), "C"},
        {"restart", 'r', 0, G_OPTION_ARG_FILENAME, &szRestart,
         N_("Restart calculation of database from \"filename\"."), "filename"},
        {"threshold", 't', 0, G_OPTION_ARG_STRING, &szEpsilon,
         N_("The convergence threshold (T). Default is 1e-5"), "T"},
        {"no-checkpoint", 'n', G_OPTION_FLAG_REVERSE, G_OPTION_ARG_NONE, &fCheckPoint,
         N_("Do not write a checkpoint file after each iteration"), NULL},
        {"outfile", 'f', 0, G_OPTION_ARG_FILENAME, &szOutput,
         N_("Output filename. Default is hyper<C>.bd"), "filename"},
        {NULL, 0, 0, (GOptionArg) 0, NULL, NULL, NULL}
    };

    GError *error = NULL;
    GOptionContext *context;

    /* i18n */

    MT_InitThreads();
    setlocale(LC_ALL, "");
    bindtextdomain(PACKAGE, LOCALEDIR);
    textdomain(PACKAGE);

    g_set_print_handler(print_utf8_to_locale);

    context = g_option_context_new(NULL);
    g_option_context_add_main_entries(context, ao, PACKAGE);
    g_option_context_parse(context, &argc, &argv, &error);
    g_option_context_free(context);

    if (error) {
        g_printerr("%s\n", error->message);
        exit(EXIT_FAILURE);
    }

    if (argc > 1) {
        g_printerr(_("Unexpected argument: %s\n"), argv[1]);
        exit(EXIT_FAILURE);
    }

    /* parse options */

    if (szEpsilon) {
        pch = szEpsilon;
        while (g_ascii_isspace(*pch))
            ++pch;
        if (*pch == '+' || *pch == '-')
            ++pch;

        errno = 0;
        rParsedEpsilon = g_strtod(szEpsilon, &pchEnd);
        if (!g_ascii_strncasecmp(pch, "nan", 3) || !g_ascii_strncasecmp(pch, "inf", 3) ||
            pchEnd == szEpsilon || *pchEnd || errno == ERANGE ||
            rParsedEpsilon > 1.0 || rParsedEpsilon < 0.0) {
            g_printerr(_("Valid thresholds are 0.0 - 1.0\n"));
            exit(1);
        }
        rEpsilon = rParsedEpsilon;
    }

    if (nC < 1 || nC > 3) {
        g_printerr(_("Invalid number of chequers. Try `makehyper --help' for usage information\n"));
        exit(1);
    }

    if (!szOutput)
        szOutput = g_strdup_printf("hyper%d.bd", nC);

    if (fCheckPoint)
        szCheckpoint = g_strdup_printf("%s.tmp", szOutput);

    /* start calculation */

    time(&t2);

    g_print(_("Number of chequers: %d\n"), nC);

    nPos = Combination(25 + nC, nC);

    g_print("%-40s: %d\n", _("Total number of one sided positions"), nPos);
    g_print("%-40s: %d\n", _("Total number of two sided positions"), nPos * nPos);
    g_print("%-40s: %d %s\n", _("Estimated size of file"), nPos * nPos * 28 + 40,  _("bytes"));
    g_print("%-40s: %s\n", _("Output file"), szOutput);
    g_print("%-40s: %e\n", _("Convergence threshold"), rEpsilon);

    /* Iteration 0 */

    time(&t0);

    g_print(_("*** Obtain start guess ***\n"));

    SetCubeInfo(&ci, 1, -1, 0, 0, NULL, FALSE, FALSE, FALSE, HyperVariation(nC));
    SetCubeInfo(&ciJacoby, 1, -1, 0, 0, NULL, FALSE, TRUE, FALSE, HyperVariation(nC));

    aheEquity = (hyperequity *) g_malloc(nPos * nPos * sizeof(*aheEquity));

    if (!szRestart) {
        g_print(_("0-vector start guess\n"));
        StartGuessHyper(aheEquity, nC, pbc);
    } else {
        g_print(_("Start from file\n"));
        StartFromDatabase(aheEquity, nC, szRestart);
    }

    time(&t1);

    g_print(_("Time for start guess: %d seconds\n"), (int) (t1 - t0));

    it = 1;

    do {

        time(&t0);

        g_print(_("*** Iteration %03d *** \n"), it);

        CalcNewEquity(aheEquity, nC, arNorm);

        rNorm = NormOO(arNorm, 10);

        g_print(_("norm of delta: %g\n"), rNorm);

        if (fCheckPoint && rNorm > rEpsilon)
            WriteHyperFile(szCheckpoint, aheEquity, nC);

        time(&t1);
        g_print(_("Time for iteration %03d: %d seconds\n"), it, (int) (t1 - t0));

        ++it;

    } while (rNorm > rEpsilon);

    time(&t0);

    if (WriteHyperFile(szOutput, aheEquity, nC)) {
        if (fCheckPoint)
            g_unlink(szCheckpoint);
    } else {
        fError = TRUE;
    }

    time(&t1);

    g_print(_("Time for writing final file: %d seconds\n"), (int) (t1 - t0));

    g_free(aheEquity);
    g_free(szCheckpoint);
    g_free(szOutput);

    time(&t3);

    g_print(_("Total time: %d seconds\n"), (int) (t3 - t2));

    if (fError)
        return  EXIT_FAILURE;

    return 0;
}
