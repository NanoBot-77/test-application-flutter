import 'package:material_ui/material_ui.dart';

import 'screens/moderation_test_screen.dart';

void main() {
  runApp(const MainApp());
}

class MainApp extends StatelessWidget {
  const MainApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ONNX Moderation Test',
      debugShowCheckedModeBanner: false,
      // theme: ThemeData.dark(colorSchemeSeed: Colors.indigo, useMaterial3: true),
      theme: ThemeData.dark(useMaterial3: true),
      home: const ModerationTestScreen(),
    );
  }
}
